"""Byte-level causal transformer. Parameters use [input, output] order."""
import numpy as np
from tensor import Tensor, backend, no_grad, AdamW

def layout(width,layers,length):
    yield 256,width
    yield length,width
    for _ in range(layers):
        yield width,3*width
        yield width,width
        yield width,4*width
        yield 4*width,width
    yield width,256

def memory_plan(width=640,layers=6,length=64,compact=False):
    """Lower bound only. Excludes activations, temporary arrays and runtime."""
    if width%10 or min(width,layers,length)<1: raise ValueError('Invalid architecture')
    weights=sum(a*b for a,b in layout(width,layers,length))
    return dict(parameters=weights,weight_bytes=weights*4,
                moment_bytes=weights*(4 if compact else 8),
                minimum_training_bytes=weights*(8 if compact else 12)+length*length*4)

def initial(seed=711,width=640,layers=6,length=64):
    rng=np.random.default_rng(seed)
    for shape in layout(width,layers,length):
        w=rng.standard_normal(shape,dtype=np.float32)
        w*=.02
        yield w

def forward(params,x,mask,reference=False):
    p=iter(params)
    b,t=x.shape
    h=next(p)[x]+next(p)[:t]
    for _ in range((len(params)-3)//4):
        h=transform(h,p,mask,reference)
    return transform(h,p,mask,reference,head=True)

def transform(h,p,mask,reference=False,head=False,cache=None,offset=0):
    b,t,d=h.shape
    def norm(a):
        z=a-a.mean(-1,keepdim=True) if reference else a-a.mean()
        return z*((z*z).mean(-1,keepdim=True)+1e-5)**-.5 if reference else z*((z*z).mean()+1e-5)**-.5
    def swap(a,i,j): return a.transpose(i,j) if reference else a.swap(i,j)
    def linear(a,w):
        rows=a.reshape(-1,w.shape[0])
        if not reference and hasattr(w,'project'):
            return Tensor(w.project(rows.data).reshape(b,t,w.shape[1]))
        return (rows@w).reshape(b,t,w.shape[1])
    if head: return linear(norm(h),next(p))
    packed=linear(norm(h),next(p)).reshape(b,t,3,10,d//10)
    q,k,v=[swap(packed[:,:,i],1,2) for i in range(3)]
    if cache is not None:
        for i,item in enumerate((k,v)):
            if offset==0:
                shape=(*item.shape[:2],mask.shape[0],item.shape[-1])
                cache[i]=item.data.new_empty(shape) if item.device.startswith('aten:') else item.xp.empty(shape,dtype=item.dtype)
            cache[i][:,:,offset:offset+t]=item.data
        k,v=(Tensor(a[:,:,:offset+t]) for a in cache)
    scores=(q@swap(k,2,3))*((d//10)**-.5)+mask[offset:offset+t,:offset+t]
    probs=scores.softmax(-1) if reference else scores.softmax()
    h=h+linear(swap(probs@v,1,2).reshape(b,t,d),next(p))
    h=h+linear(linear(norm(h),next(p)).relu(),next(p))
    return h


class LM:
    def __init__(self,device='cpu',seed=711,width=640,layers=6,length=64,compact=False,recompute=False,*,_weights=None,offload=False):
        self.offload=offload
        self.recompute=recompute
        self.compact=compact
        if width%10 or min(width,layers,length)<1: raise ValueError('Invalid architecture')
        self.xp=xp=backend(device)
        self.config=(seed,width,layers,length)
        self.params=[]
        shapes=layout(width,layers,length) if _weights is not None else ()
        for i,shape in enumerate(shapes):
            w=_weights[f'arr_{i}']
            if w.shape!=shape or w.dtype!=np.float32:
                raise ValueError('Invalid checkpoint weights')
            self.params.append(Tensor(xp.asarray(w),True))
        if _weights is None:
            self.params=[Tensor(xp.asarray(w),True) for w in initial(*self.config)]
        self.mask=xp.triu(xp.full((length,length),-np.inf,dtype='f'),1)
        self.opt=None

    def __call__(self,x):
        return forward(self.params,self.xp.asarray(x),self.mask)

    def train_step(self,x,y):
        if x.shape!=y.shape or len(x.shape)!=2 or min(x.shape)<1 or x.shape[1]>self.config[-1]:
            raise ValueError('Expected equal nonempty batch and target sequences within context')
        for ids in (x,y):
            if isinstance(ids,np.ndarray) and (ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>255):
                raise ValueError('Expected integer byte IDs in [0,255]')
        if any(p.grad is not None for p in self.params):
            raise RuntimeError('Clear external gradients before train_step')
        if self.opt is None: self.opt=AdamW(self.params,compact=self.compact,offload=self.offload)
        if self.recompute: return self._checkpoint_step(x,y)
        loss=self(x).ce(self.xp.asarray(y))
        if not bool(self.xp.isfinite(loss.data)): raise FloatingPointError("Nonfinite loss")
        self.opt.backward_step(loss)
        value=loss.data
        del loss

        return float(value)

    def _checkpoint_step(self,x,y):
        # Each block owns distinct weights. Rebuild just one tape at a time.
        x=self.xp.asarray(x)
        embedding=self.params[0][x]+self.params[1][:x.shape[1]]
        with no_grad():
            boundaries=[embedding.data]
            for i in range(2,len(self.params)-1,4):
                h=transform(Tensor(boundaries[-1]),iter(self.params[i:i+4]),self.mask)
                boundaries.append(h.data)
        leaf=Tensor(boundaries.pop(),True)
        loss=transform(leaf,iter(self.params[-1:]),self.mask,head=True).ce(self.xp.asarray(y))
        if not bool(self.xp.isfinite(loss.data)): raise FloatingPointError("Nonfinite loss")
        self.opt.step_id+=1
        def consume(p):
            if p in self.opt.lookup: self.opt.update(p)
        loss.backward(consume=consume)
        gradient=leaf.grad
        for i in range(len(self.params)-5,1,-4):
            leaf=Tensor(boundaries.pop(),True)
            block=transform(leaf,iter(self.params[i:i+4]),self.mask)
            block.backward(gradient,consume=consume)
            gradient=leaf.grad
        embedding.backward(gradient,consume=consume)
        return float(loss.data)

    def decode(self,prefix,count,temperature=0.,top_k=0,seed=711):
        """Greedy byte IDs. Rebuild at context rollover for learned positions."""
        if not np.isfinite(temperature) or temperature<0 or not 0<=top_k<=256:
            raise ValueError("Invalid sampling settings")
        rng=np.random.default_rng(seed)
        ids=list(prefix)
        if not ids or count<0: raise ValueError('Invalid prefix or count')
        limit=self.config[-1]
        cache=[[None,None] for _ in range(self.config[2])]
        offset=0
        for _ in range(count):
            with no_grad():
                if offset==limit: offset=0
                tokens=ids[-limit:] if offset==0 else ids[-1:]
                p=iter(self.params)
                h=next(p)[self.xp.asarray([tokens])]+next(p)[offset:offset+len(tokens)]
                for pair in cache:
                    h=transform(h,p,self.mask,cache=pair,offset=offset)
                logits=transform(h[:,-1:],p,self.mask,head=True)
                scores=logits.data[0,-1]
                if temperature==0:
                    token=int(scores.argmax())
                else:
                    if self.xp is not np:
                        scores=scores.cpu().numpy() if hasattr(scores,'cpu') else scores.get()
                    order=np.argsort(-scores,kind='stable')[:top_k or 256]
                    values=scores[order].astype(np.float64)
                    prob=np.exp((values-values[0])/temperature)
                    token=int(rng.choice(order,p=prob/prob.sum()))
                offset+=len(tokens)
                ids.append(token)
            yield token

    def generate(self,prompt,count):
        prefix=prompt.encode()
        return (prefix+bytes(self.decode(prefix,count))).decode(errors='replace')

    def save(self,path,dataset='',batch=0):
        import os,tempfile
        from pathlib import Path
        arrays=[p.data for p in self.params]
        if self.opt: arrays.extend(a for pair in self.opt.states for a in pair)
        import zipfile
        temp=None
        try:
            with tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
                temp=Path(f.name)
                with zipfile.ZipFile(f,'w',allowZip64=True) as archive:
                    def write(name,array):
                        with archive.open(name+'.npy','w',force_zip64=True) as output:
                            np.lib.format.write_array(output,np.asarray(array),allow_pickle=False)
                    for i,array in enumerate(arrays):
                        if self.xp is np:
                            host=array
                        elif hasattr(array,'cpu'):
                            host=array.cpu().float().numpy()
                        else:
                            host=array.get()
                        write(f'arr_{i}',host)
                        del host
                    for key,value in dict(config=self.config,compact=self.compact,dataset=dataset,
                                          batch=batch,step=self.opt.step_id if self.opt else 0,
                                          lr=self.opt.lr if self.opt else 0.).items():
                        write(key,value)
            os.replace(temp,path)
        finally:
            if temp is not None: temp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path,device='cpu',training=False,offload=False):
        with np.load(path,allow_pickle=False) as f:
            model=cls(device,*map(int,f['config']),compact=bool(f.get('compact',False)),_weights=f,offload=offload)
            targets=[]
            if training and (int(f['step'])<0 or not np.isfinite(float(f['lr'])) or float(f['lr'])<0):
                raise ValueError('Invalid optimizer settings')
            if training and int(f['step']):
                model.opt=AdamW(model.params,float(f['lr']),model.compact,offload)
                model.opt.step_id=int(f['step'])
                targets.extend(a for pair in model.opt.states for a in pair)
            for i,a in enumerate(targets,len(model.params)):
                w=f[f'arr_{i}']
                if model.compact and i>=len(model.params):
                    if w.dtype==np.uint16 and device!='cpu':
                        from tensor import unpack_moment
                        w=unpack_moment(w)
                    elif w.dtype==np.float32 and device=='cpu':
                        from tensor import pack_moment
                        w=pack_moment(w)
                expected=np.uint16 if model.compact and device=='cpu' and i>=len(model.params) else np.float32
                if w.shape!=a.shape or w.dtype!=expected: raise ValueError('Incompatible tensor')
                a[:]=model.xp.from_numpy(w) if offload else model.xp.asarray(w)
            return model

def batches(raw,length,batch,seed,train):
    cut=len(raw)*9//10
    data=np.frombuffer(raw,np.uint8)
    data=data[:cut] if train else data[cut:]
    indices=np.arange(0,len(data)-length,length)
    if train: np.random.default_rng(seed).shuffle(indices)
    for i in range(0,len(indices),batch):
        rows=data[indices[i:i+batch,None]+np.arange(length+1)]
        rows=rows.astype(np.int64)
        yield rows[:,:-1],rows[:,1:]

