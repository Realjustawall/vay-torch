"""Run in fresh processes with OPENBLAS_NUM_THREADS=4."""
import sys,time,json,hashlib,math,psutil
from pathlib import Path
from language import *

mode,path,steps,device=sys.argv[1:]
raw=Path(path).read_bytes()
clock=time.perf_counter
report=dict(mode=mode,sha256=hashlib.sha256(raw).hexdigest(),steps=int(steps),device=device,
            seed=711,numpy=np.__version__,batch=8,length=64)
start=clock()
if mode in ('vay','compact','lowram','exact'):
    model=LM(device,compact=mode in ('compact','lowram'),recompute=mode in ('lowram','exact'))
    train=model.train_step
    params=model.params
    ctx=no_grad
    def predict(x,y):
        z=model(x)
        return float(z.ce(model.xp.asarray(y)).data),int((z.data.argmax(-1)==model.xp.asarray(y)).sum())
    def token(x): return int(model(x).data[0,-1].argmax())
    def sync():
        if device.startswith('aten:'):
            model.xp.cuda.synchronize()
            report['pool_bytes']=model.xp.cuda.max_memory_reserved()
        elif device!='cpu':
            model.xp.cuda.get_current_stream().synchronize()
            report['pool_bytes']=model.xp.get_default_memory_pool().total_bytes()
elif mode=='torch':
    import torch
    torch.set_num_threads(4)
    report['torch']=torch.__version__
    params=[torch.tensor(a,device=device,requires_grad=True) for a in initial()]
    mask=torch.full((64,64),-math.inf,device=device).triu(1)
    opt=torch.optim.AdamW(params,lr=.0003,foreach=False)
    ctx=torch.no_grad
    def logits(x): return forward(params,torch.as_tensor(x,device=device),mask,True)
    def ce(z,y): return torch.nn.functional.cross_entropy(z.reshape(-1,256),torch.as_tensor(y,device=device).reshape(-1))
    def train(x,y):
        opt.zero_grad(set_to_none=True)
        loss=ce(logits(x),y)
        loss.backward()
        opt.step()
        return loss.item()
    def predict(x,y):
        z=logits(x)
        return ce(z,y).item(),(z.argmax(-1)==torch.as_tensor(y,device=device)).sum().item()
    def token(x): return logits(x)[0,-1].argmax().item()
    def sync():
        if device!='cpu':
            torch.cuda.synchronize()
            report['pool_bytes']=torch.cuda.max_memory_reserved()
else: raise ValueError(mode)
sync()
report.update(setup_s=clock()-start,parameters=sum(math.prod(p.shape) for p in params))
def phase(name,fn):
    start=clock()
    cpu=time.process_time()
    count=fn()
    sync()
    elapsed=clock()-start
    mem=psutil.Process().memory_info()
    report[name]=dict(seconds=elapsed,tokens=count,tokens_s=count/elapsed,
        cpu_seconds=time.process_time()-cpu,rss=mem.rss,process_peak=mem.peak_wset)
    print(name,report[name],file=sys.stderr,flush=True)
def fit():
    from itertools import islice
    losses=[]
    for x,y in islice(batches(raw,64,8,711,True),int(steps)):
        losses.append(train(x,y))
    if len(losses)!=int(steps) or not np.isfinite(losses).all(): raise ValueError('Incomplete run')
    report['losses']=losses
    return len(losses)*512
def evaluate():
    loss=correct=n=0
    for x,y in batches(raw,64,8,711,False):
        l,c=predict(x,y)
        loss+=l*y.size
        correct+=c
        n+=y.size
    report.update(loss=loss/n,perplexity=math.exp(loss/n),accuracy=correct/n)
    return n
def generate():
    ids=list(b'ROMEO:')
    for i in range(64):
        ids.append(token(np.array([ids[-64:]])))
    report['sample']=bytes(ids).decode(errors='replace')
    return 64
phase('train',fit)
with ctx():
    phase('test',evaluate)
    phase('decode',generate)
print(json.dumps(report,indent=2))
