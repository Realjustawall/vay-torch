"""Byte-level causal transformer. Parameters use [input, output] order."""
import numpy as np
from tensor import Tensor, backend, no_grad, AdamW

def initial(seed=711,width=640,layers=6,length=64):
    rng=np.random.default_rng(seed)
    def weight(a,b): return rng.standard_normal((a,b),dtype=np.float32)*.02
    yield weight(256,width)
    yield weight(length,width)
    for _ in range(layers):
        yield weight(width,3*width)
        yield weight(width,width)
        yield weight(width,4*width)
        yield weight(4*width,width)
    yield weight(width,256)

def forward(params,x,mask,reference=False):
    p=iter(params)
    b,t=x.shape
    h=next(p)[x]+next(p)[:t]
    d=h.shape[-1]
    def norm(a):
        z=a-a.mean(-1,keepdim=True) if reference else a-a.mean()
        return z*((z*z).mean(-1,keepdim=True)+1e-5)**-.5 if reference else z*((z*z).mean()+1e-5)**-.5
    def swap(a,i,j): return a.transpose(i,j) if reference else a.swap(i,j)
    def linear(a,w): return (a.reshape(-1,w.shape[0])@w).reshape(b,t,w.shape[1])
    for _ in range((len(params)-3)//4):
        packed=linear(norm(h),next(p)).reshape(b,t,3,10,d//10)
        q,k,v=[swap(packed[:,:,i],1,2) for i in range(3)]
        scores=(q@swap(k,2,3))*((d//10)**-.5)+mask[:t,:t]
        probs=scores.softmax(-1) if reference else scores.softmax()
        h=h+linear(swap(probs@v,1,2).reshape(b,t,d),next(p))
        h=h+linear(linear(norm(h),next(p)).relu(),next(p))
    return linear(norm(h),next(p))

class LM:
    def __init__(self,device='cpu',seed=711,width=640,layers=6,length=64):
        if width%10 or min(width,layers,length)<1: raise ValueError('Invalid architecture')
        self.xp=xp=backend(device)
        self.config=(seed,width,layers,length)
        self.params=[Tensor(xp.asarray(w),True) for w in initial(*self.config)]
        self.mask=xp.triu(xp.full((length,length),-np.inf,dtype='f'),1)
        self.opt=None

    def __call__(self,x):
        return forward(self.params,self.xp.asarray(x),self.mask)

    def train_step(self,x,y):
        if self.opt is None: self.opt=AdamW(self.params)
        loss=self(x).ce(self.xp.asarray(y))
        loss.backward()
        value=loss.data
        del loss
        self.opt.step()
        return float(value)

    def generate(self,prompt,count):
        ids=list(prompt.encode())
        if not ids: raise ValueError('Empty prompt')
        with no_grad():
            for _ in range(count):
                ids.append(int(self(self.xp.asarray([ids[-self.config[-1]:]])).data[0,-1].argmax()))
        return bytes(ids).decode(errors='replace')

    def save(self,path,dataset='',batch=0):
        import os,tempfile
        from pathlib import Path
        arrays=[p.data for p in self.params]
        if self.opt: arrays.extend(a for pair in self.opt.states for a in pair)
        with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
            np.savez(f,*(a if self.xp is np else (a.cpu().numpy() if hasattr(a,'cpu') else a.get()) for a in arrays),
                     config=self.config,dataset=dataset,batch=batch,step=self.opt.step_id if self.opt else 0,
                     lr=self.opt.lr if self.opt else 0.)
        os.replace(f.name,path)

    @classmethod
    def load(cls,path,device='cpu',training=False):
        with np.load(path,allow_pickle=False) as f:
            model=cls(device,*map(int,f['config']))
            targets=[p.data for p in model.params]
            if training and int(f['step']):
                model.opt=AdamW(model.params,float(f['lr']))
                model.opt.step_id=int(f['step'])
                targets.extend(a for pair in model.opt.states for a in pair)
            for i,a in enumerate(targets):
                w=f[f'arr_{i}']
                if w.shape!=a.shape or w.dtype!=np.float32: raise ValueError('Incompatible tensor')
                a[:]=model.xp.asarray(w)
            return model

def batches(raw,length,batch,seed,train):
    cut=len(raw)*9//10
    data=np.frombuffer(raw[:cut] if train else raw[cut:],np.uint8).astype(np.int64)
    indices=np.arange(0,len(data)-length,length)
    if train: np.random.default_rng(seed).shuffle(indices)
    for i in range(0,len(indices),batch):
        rows=data[indices[i:i+batch,None]+np.arange(length+1)]
        yield rows[:,:-1],rows[:,1:]

