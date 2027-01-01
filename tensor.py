"""First-order reverse mode, NumPy or CuPy arrays. No torch dependency."""
import numpy as np
from contextvars import ContextVar
from contextlib import contextmanager

tracking = ContextVar('tracking', default=True)

@contextmanager
def no_grad():
    token = tracking.set(False)
    try:
        yield
    finally:
        tracking.reset(token)

def backend(device):
    if device == 'cpu':
        return np
    if device.startswith('aten:'):
        from accelerator import Accelerator
        return Accelerator(device)
    if device.startswith('cuda'):
        import cupy
        cupy.cuda.Device(int(device.split(':')[1]) if ':' in device else 0).use()
        return cupy
    raise ValueError(device)

class Tensor:
    def __init__(self, data, requires_grad=False, edges=()):
        self.data = data if hasattr(data,'shape') else np.asarray(data)
        self.grad = None
        self.edges = [(x,f) for x,f in edges if x.requires_grad] if tracking.get() else []
        self.requires_grad = requires_grad or bool(self.edges)
        if self.requires_grad and not (self.data.is_floating_point() if hasattr(self.data,'is_floating_point') else self.data.dtype.kind=='f'):
            raise TypeError('Floating point gradients only')

    @property
    def shape(self): return self.data.shape
    @property
    def dtype(self): return self.data.dtype
    @property
    def device(self):
        if hasattr(self.data,'is_floating_point'): return 'aten:'+str(self.data.device)
        return 'cpu' if isinstance(self.data,(np.ndarray,np.generic)) else f'cuda:{self.data.device.id}'
    @property
    def xp(self): return backend(self.device)

    def to(self,device,dtype=None):
        xp = backend(device)
        a = self.data
        if self.device!=device and self.device!="cpu":
            a=a.cpu().numpy() if self.device.startswith("aten:") else a.get()
        return Tensor(xp.asarray(a,dtype),self.requires_grad)

    def backward(self, seed=None, *, consume=None):
        if not self.requires_grad or (seed is None and np.prod(self.shape)!=1):
            raise ValueError('Expected differentiable scalar or explicit seed')
        order,seen=[],set()
        def visit(x):
            if x in seen: return
            seen.add(x)
            for p,_ in x.edges: visit(p)
            order.append(x)
        visit(self)
        del visit
        grads={self:self.xp.ones_like(self.data) if seed is None else seed}
        seen.clear()
        while order:
            x=order.pop()
            g=grads.pop(x)
            if not x.edges:
                x.grad=g if x.grad is None else x.grad+g
                if consume is not None:
                    consume(x)
            for p,fn in x.edges:
                v=fn(g)
                while v.ndim>len(p.shape): v=v.sum(0)
                for i,n in enumerate(p.shape):
                    if n==1 and v.shape[i]!=1: v=v.sum(i,keepdims=True)
                grads[p]=v if p not in grads else grads[p]+v

            if consume is not None:
                x.edges.clear()

    def __add__(self,b):
        if not isinstance(b,Tensor): return Tensor(self.data+b,edges=[(self,lambda g:g)])
        return Tensor(self.data+b.data,edges=[(self,lambda g:g),(b,lambda g:g)])
    __radd__=__add__
    def __mul__(self,b):
        if not isinstance(b,Tensor): return Tensor(self.data*b,edges=[(self,lambda g:g*b)])
        return Tensor(self.data*b.data,edges=[(self,lambda g:g*b.data),(b,lambda g:g*self.data)])
    __rmul__=__mul__
    def __sub__(self,b): return self+b*(-1)
    def __pow__(self,n):
        return Tensor(self.data**n,edges=[(self,lambda g:g*n*self.data**(n-1))])
    def __matmul__(self,b):
        a=self.data
        if min(a.ndim,b.data.ndim)<2: raise ValueError('Use reshape for vectors')
        return Tensor(a@b.data,edges=[(self,lambda g:g@b.data.swapaxes(-1,-2)),
            (b,lambda g:a.swapaxes(-1,-2)@g)])
    def reshape(self,*s): return Tensor(self.data.reshape(*s),edges=[(self,lambda g:g.reshape(self.shape))])
    def swap(self,i,j): return Tensor(self.data.swapaxes(i,j),edges=[(self,lambda g:g.swapaxes(i,j))])
    def mean(self,axis=-1):
        return Tensor((self.data.mean(axis,True) if self.device.startswith("aten:") else self.data.mean(axis,keepdims=True)),edges=[(self,lambda g:self.xp.broadcast_to(g/self.shape[axis],self.shape))])
    def __getitem__(self,key):
        def pull(g):
            out=self.xp.zeros_like(self.data)
            if isinstance(key,slice) or (isinstance(key,tuple) and all(isinstance(k,(int,slice)) for k in key)):
                out[key]=g
                return out
            if self.device.startswith('aten:'): self.xp.scatter(out,key,g)
            else: self.xp.add.at(out,key,g)
            return out
        return Tensor(self.data[key],edges=[(self,pull)])
    def relu(self):
        return Tensor(self.xp.maximum(self.data,0),edges=[(self,lambda g:g*(self.data>0))])
    def softmax(self):
        a=self.data
        e=self.xp.exp(a-(a.amax(-1,True) if self.device.startswith('aten:') else a.max(-1,keepdims=True)))
        reduce=lambda x:x.sum(-1,keepdim=True) if self.device.startswith("aten:") else x.sum(-1,keepdims=True)
        p=e/reduce(e)
        return Tensor(p,edges=[(self,lambda g:p*(g-reduce(p*g)))])
    def ce(self,y):
        xp=self.xp
        a=self.data.reshape(-1,self.shape[-1])
        rows=xp.arange(len(a))
        z=a-(a.amax(1,True) if self.device.startswith('aten:') else a.max(1,keepdims=True))
        e=xp.exp(z)
        d=e.sum(1)
        loss=(xp.log(d)-z[rows,y.ravel()]).mean()
        if not tracking.get(): return Tensor(loss)
        p=e/d[:,None]
        p[rows,y.ravel()]-=1
        return Tensor(loss,edges=[(self,lambda g:p.reshape(self.shape)*(g/len(a)))])



def pack_moment(x):
    # Round FP32 to nearest even BF16, retaining the full exponent range.
    u=x.view(np.uint32)
    return ((u+0x7fff+((u>>16)&1))>>16).astype(np.uint16)

def unpack_moment(x):
    return (x.astype(np.uint32)<<16).view(np.float32)

class AdamW:
    def __init__(self,params,lr=0.0003,compact=False,offload=False):
        self.offload=offload
        self.params=list(params)
        self.lr=lr
        self.step_id=0
        self.compact=compact
        self.kernel=None
        if compact and self.params and self.params[0].device=='cpu':
            import ctypes as ct
            from pathlib import Path
            path=Path(__file__).with_name('moments.dll')
            if path.is_file():
                self.kernel=ct.CDLL(str(path)).update_compact
                self.kernel.argtypes=[ct.c_void_p]*4+[ct.c_size_t]+[ct.c_float]*3
                self.kernel.restype=None
        def zeros(p):
            if offload:
                if not p.device.startswith('aten:'): raise ValueError('Offload requires ATen CUDA')
                return p.xp.zeros_like(p.data,device='cpu',dtype=p.xp.bfloat16 if compact else p.dtype)
            if not compact: return p.xp.zeros_like(p.data)
            if p.device=='cpu' and p.dtype==np.float32: return np.zeros(p.shape,np.uint16)
            if p.device.startswith('aten:'): return p.xp.zeros_like(p.data,dtype=p.xp.bfloat16)
            raise ValueError('Compact moments require CPU float32 or ATen CUDA')
        self.states=[(zeros(p),zeros(p)) for p in self.params]
        self.lookup=dict(zip(self.params,self.states))

    def backward_step(self,loss):
        # Only for independent storage, without parameter views or tied aliases.
        self.step_id+=1
        loss.backward(consume=self.update)

    def step(self):
        self.step_id+=1
        for p in self.params:
            self.update(p)

    def update(self,p):
        m,v=self.lookup[p]
        t=self.step_id
        xp=p.xp
        if p.device.startswith('aten:'):
            if self.offload:
                m=m.to(p.data.device,dtype=p.dtype)
                v=v.to(p.data.device,dtype=p.dtype)
            elif self.compact:
                m,v=m.float(),v.float()
            m.lerp_(p.grad,.1)
            v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            denom=v.sqrt().div_((1-.999**t)**.5).add_(1e-8)
            p.data.mul_(1-self.lr*.01).addcdiv_(m,denom,value=-self.lr/(1-.9**t))
            if self.compact or self.offload:
                self.lookup[p][0].copy_(m)
                self.lookup[p][1].copy_(v)
            del denom
        elif xp is not np:
            m*=.9
            m+=.1*p.grad
            v*=.999
            v+=.001*p.grad*p.grad
            p.data*=1-self.lr*.01
            p.data-=self.lr/(1-.9**t)*m/(xp.sqrt(v/(1-.999**t))+1e-8)
        else:
            # Keep temporary arrays within a small block, including for large matrices.
            g=p.grad.reshape(-1)
            a=p.data.reshape(-1)
            if not np.shares_memory(a,p.data):
                raise ValueError('AdamW requires contiguous weights')
            if (self.kernel and g.dtype==a.dtype==np.float32 and a.size==g.size
                    and all(z.flags.c_contiguous and z.flags.aligned for z in (a,g,m,v))
                    and m.dtype==v.dtype==np.uint16 and m.size==v.size==a.size):
                self.kernel(a.ctypes.data,g.ctypes.data,m.ctypes.data,v.ctypes.data,
                            a.size,1-self.lr*.01,self.lr/(1-.9**t),1-.999**t)
                p.grad=None
                return
            for i in range(0,g.size,65536):
                sl=slice(i,i+65536)
                u,r=m.reshape(-1)[sl],v.reshape(-1)[sl]
                if self.compact:
                    u,r=unpack_moment(u),unpack_moment(r)
                u*=.9
                u+=.1*g[sl]
                r*=.999
                r+=.001*g[sl]*g[sl]
                a[sl]*=1-self.lr*.01
                a[sl]-=self.lr/(1-.9**t)*u/(np.sqrt(r/(1-.999**t))+1e-8)
                if self.compact:
                    m.reshape(-1)[sl]=pack_moment(u)
                    v.reshape(-1)[sl]=pack_moment(r)
        p.grad=None
