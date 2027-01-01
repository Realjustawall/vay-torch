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
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

if __name__=='__main__':
    import sys
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--engine',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--int8',action='store_true')
    p.add_argument('--export-vlm',type=Path)
    p.add_argument('--temperature',type=float,default=0.)
    p.add_argument('--top-k',type=int,default=0)
    p.add_argument('--seed',type=int,default=711)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--tokens',type=int,default=24)
    p.add_argument('--prompt',default='The capital of France is')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--profile',choices=['stream','lean'],default='lean')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--interactive',action='store_true')
    args=p.parse_args()
    if args.int8 and not args.export_vlm: p.error('--int8 requires --export-vlm')
    if not args.model.is_file() or args.tokens<1: p.error('Invalid model or token count')
    if args.interactive and (args.compare or args.out):
        p.error('Use interactive mode without compare or report')
    def prompts():
        while True:
            try: line=input('> ')
            except EOFError: return
            if line=='/exit': return
            if line.strip(): yield line
    if args.model.suffix.lower() in ('.npz','.vlm'):
        from inference import TextSession,export
        if args.compare or args.engine or args.reverse:
            p.error('Engine comparison requires GGUF')
        if args.export_vlm:
            if args.model.suffix.lower()!='.npz' or args.export_vlm.suffix.lower()!='.vlm':
                p.error('Export requires NPZ input and a new .vlm destination')
            export(args.model,args.export_vlm,args.int8)
            raise SystemExit
        if args.out and args.out.exists(): p.error('Use a new output path')
        session=TextSession(args.model,args.device)
        for prompt in prompts() if args.interactive else [args.prompt]:
            start=time.perf_counter()
            first=None
            chunks=[]
            for chunk in session.stream(prompt,args.tokens,args.temperature,args.top_k,args.seed):
                if first is None: first=1000*(time.perf_counter()-start)
                if args.out: chunks.append(chunk)
                print(chunk,end='',flush=True)
            print()
            if args.out:
                record=dict(open_ms=session.open_ms,first_text_ms=first,
                            elapsed_ms=1000*(time.perf_counter()-start),output=''.join(chunks))
                with args.out.open('x',encoding='utf8') as dest: json.dump(record,dest)
        raise SystemExit
    if args.export_vlm or args.top_k or args.temperature or args.seed!=711 or args.device!='cpu':
        p.error('These options require a VayTorch language checkpoint')
    if not args.engine or not args.engine.is_file(): p.error('Supply --engine for GGUF')
    if not 128<=args.context<=131072 or args.tokens>=args.context:p.error('Invalid context or token count')
    if args.out and args.out.exists():p.error('Use a new output path')
    with args.model.open('rb') as f:
        if f.read(4)!=b'GGUF':p.error('Expected GGUF')
    if args.interactive:
        run(args,True,prompts(),lambda answer,s:print(answer,flush=True))
        raise SystemExit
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
