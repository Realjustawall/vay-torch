"""Isolated local inference with a caller-selected GGUF server."""
import argparse,json,secrets,socket,statistics,subprocess,tempfile,time,urllib.request
from pathlib import Path
import psutil

def sample_gpu():
    p=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=6)
    return int(p.stdout.splitlines()[0])

def run(args,lean,prompts,on_result=None):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        key=secrets.token_hex(32)
        (folder/'key').write_text(key+'\n')
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port=s.getsockname()[1]
        gpu=sample_gpu() if args.compare else None
        flags=['--load-mode','none','--no-repack','--no-host','--cache-ram','0','-b','64','-ub','64'] if lean else []
        if lean and args.profile=='stream':flags=['--load-mode','none']
        cmd=[args.engine,'-m',args.model,'--host','127.0.0.1','--port',str(port),'--no-webui','--api-key-file',folder/'key','-np','1','-c',str(args.context),'-ngl','99','--no-warmup',*flags]
        def request(path,body=None):
            data=None if body is None else json.dumps(body).encode()
            req=urllib.request.Request(f'http://127.0.0.1:{port}/'+path,data,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=120) as r:
                return json.load(r)
        available=psutil.virtual_memory().available
        start=time.perf_counter()
        with (folder/'log').open('wb') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            child=psutil.Process(proc.pid)
            for _ in range(600):
                if proc.poll()!=None:raise RuntimeError((folder/'log').read_text(errors='replace')[-1200:])
                try:
                    if request('health')['status']=='ok':break
                except OSError:pass
                time.sleep(min(.2,.005*1.4**_))
            else:raise TimeoutError('Loading timed out')
            def snapshot():
                m=child.memory_info()
                return dict(system_available=psutil.virtual_memory().available,rss=m.rss,private=m.private,peak=m.peak_wset,gpu_delta_mib=sample_gpu()-gpu if gpu!=None else None)
            record=dict(available_before=available,profile='lean' if lean else 'default',options=flags,load=time.perf_counter()-start,loaded=snapshot(),runs=[])
            for prompt in prompts:
                now=time.perf_counter()
                result=request('completion',dict(prompt=prompt,n_predict=args.tokens,temperature=0,seed=711,cache_prompt=False,return_tokens=True))
                elapsed=time.perf_counter()-now
                output=result['content']
                ids=result.get('tokens',[])
                if not output and not ids:raise RuntimeError('Empty generation')
                if on_result:
                    on_result(output,elapsed)
                    continue
                record['runs'].append(dict(seconds=elapsed,timing=result['timings'],output=output,ids=ids,memory=snapshot()))
            return record
        finally:
            if proc.poll()==None:proc.terminate()
            proc.wait(timeout=15)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--engine',required=True,type=Path)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--tokens',type=int,default=24)
    p.add_argument('--prompt',default='The capital of France is')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--profile',choices=['stream','lean'],default='lean')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--interactive',action='store_true')
    args=p.parse_args()
    if args.interactive:
        if args.compare or args.out: p.error('Use interactive mode without compare or report')
        def prompts():
            while True:
                try: line=input('> ')
                except EOFError: return
                if line=='/exit': return
                if line.strip(): yield line
        run(args,True,prompts(),lambda answer,s:print(answer,flush=True))
        raise SystemExit
    if args.context<128 or args.context>131072:p.error('Context outside supported range')
    if args.out and args.out.exists():p.error('Use a new output path')
    if not 1<=args.tokens<args.context or not args.model.is_file():p.error('Invalid input')
    with args.model.open('rb') as f:
        if f.read(4)!=b'GGUF':p.error('Expected GGUF')
    prompts=[args.prompt]
    if args.compare:
        prompts+=['The product of 17 and 12 is','Write a Python function that adds two integers:\n','The opposite of hot is','The capital of France is']
    report=dict(model=args.model.name,bytes=args.model.stat().st_size,context=args.context,tokens=args.tokens,profiles=[])
    for lean in ([args.reverse,not args.reverse] if args.compare else [True]):
        record=run(args,lean,prompts)
        report['profiles'].append(record)
        if args.out:
            with args.out.open('x' if len(report['profiles'])==1 else 'w',encoding='utf8') as dest:json.dump(report,dest,indent=2)
        print(record['profile'],record['loaded'],record['runs'][-1]['memory'],statistics.median(x['seconds'] for x in record['runs']),flush=True)
        if not args.compare:print(record['runs'][0]['output'])
    if args.compare:
        a,b=report['profiles']
        print('same outputs',all(x['output']==y['output'] and x['ids']==y['ids'] for x,y in zip(a['runs'],b['runs'])))
