"""Composable first-order layers for the NumPy / CuPy backend."""
import numpy as np
from tensor import Tensor,backend,tracking

class Sequential:
    def __init__(self,*layers):
        self.layers=layers
        self.params=[p for layer in layers for p in layer.params]
    def __call__(self,x):
        for layer in self.layers: x=layer(x)
        return x

class Linear:
    def __init__(self,d,k,rng,device='cpu'):
        xp=backend(device)
        self.weight=Tensor(xp.asarray(rng.normal(0,d**-.5,(d,k)).astype('f')),True)
        self.bias=Tensor(xp.asarray(np.zeros(k,'f')),True)
        self.params=[self.weight,self.bias]
    def __call__(self,x):
        return x@self.weight+self.bias

class Dropout:
    params=()
    def __init__(self,rate,rng):
        if not 0<=rate<1: raise ValueError(rate)
        self.rate,self.rng,self.training=rate,rng,True
    def __call__(self,x):
        if not self.training: return x
        mask=(self.rng.random(x.shape)>=self.rate).astype('f')/(1-self.rate)
        return x*x.xp.asarray(mask)

class LayerNorm:
    def __init__(self,d,device='cpu'):
        xp=backend(device)
        self.params=[Tensor(xp.asarray(v),True) for v in (np.ones(d,'f'),np.zeros(d,'f'))]
    def __call__(self,x):
        z=x-x.mean()
        return z*((z*z).mean()+1e-5)**-.5*self.params[0]+self.params[1]

class ReLU:
    params=()
    def __call__(self,x): return x.relu()

class RNN:
    def __init__(self,d,h,rng,device='cpu'):
        self.input=Linear(d,h,rng,device)
        self.hidden=Linear(h,h,rng,device)
        self.params=self.input.params+self.hidden.params
    def __call__(self,x):
        state=self.input(x[:,0]).relu()
        for i in range(1,x.shape[1]):
            state=(self.input(x[:,i])+self.hidden(state)).relu()
        return state

class Optimizer:
    def __init__(self,params,kind='sgd',lr=.01,momentum=0,decay=0):
        if kind not in ('sgd','adam','rmsprop','adagrad'): raise ValueError(kind)
        self.kind,self.lr,self.momentum,self.decay=kind,lr,momentum,decay
        self.params=list(params)
        self.state={}
    def step(self):
        for p in self.params:
            if p.grad is None: continue
            g=p.grad+self.decay*p.data
            xp=p.xp
            t,m,v=self.state.get(p,(0,0,0))
            t+=1
            if self.kind=='sgd':
                m=self.momentum*m+g
                delta=m
            elif self.kind=='adam':
                m=.9*m+.1*g
                v=.999*v+.001*g*g
                delta=(m/(1-.9**t))/(xp.sqrt(v/(1-.999**t))+1e-8)
            else:
                v=v+g*g if self.kind=='adagrad' else .99*v+.01*g*g
                delta=g/(xp.sqrt(v)+1e-8)
            self.state[p]=t,m,v
            p.data-=self.lr*delta
            p.grad=None

def cosine_lr(peak,step,total):
    if not 0<=step<=total or total<1: raise ValueError('Invalid schedule')
    return peak*.5*(1+np.cos(np.pi*step/total))

def mse(a,b):
    loss=(a-b)**2
    return loss.reshape(-1).mean()

class ConvND:
    """Valid channels-last convolution for 1D, 2D or 3D inputs."""
    def __init__(self,channels,outputs,kernel,rng,device='cpu',stride=1):
        self.kernel=tuple(kernel)
        if len(self.kernel) not in (1,2,3) or min(*self.kernel,channels,outputs,stride)<1:
            raise ValueError('Invalid convolution dimensions')
        self.stride=stride
        xp=backend(device)
        scale=(channels*np.prod(self.kernel))**-.5
        weights=rng.normal(0,scale,(*self.kernel,channels,outputs)).astype('f')
        self.params=[Tensor(xp.asarray(weights),True),Tensor(xp.asarray(np.zeros(outputs,'f')),True)]

    def __call__(self,x):
        w,b=self.params
        if len(x.shape)!=len(self.kernel)+2 or x.shape[-1]!=w.shape[-2]:
            raise ValueError('Expected batch, spatial axes, channels')
        sizes=tuple((n-k)//self.stride+1 for n,k in zip(x.shape[1:-1],self.kernel))
        if min(sizes)<1: raise ValueError('Kernel exceeds input')
        result=b
        for pos in np.ndindex(self.kernel):
            slices=tuple(slice(i,i+n*self.stride,self.stride) for i,n in zip(pos,sizes))
            rows=x[(slice(None),*slices,slice(None))].reshape(-1,x.shape[-1])
            result=rows@w[pos]+result
        return result.reshape(x.shape[0],*sizes,w.shape[-1])

class AveragePoolND:
    """Non-overlapping channels-last average pooling, dropping incomplete tiles."""
    params=()
    def __init__(self,kernel):
        self.kernel=tuple(kernel)
        if not self.kernel or min(self.kernel)<1: raise ValueError('Invalid pool size')
    def __call__(self,x):
        if len(x.shape)!=len(self.kernel)+2: raise ValueError('Wrong rank')
        sizes=[n//k for n,k in zip(x.shape[1:-1],self.kernel)]
        if min(sizes)<1: raise ValueError('Pool exceeds input')
        key=tuple(slice(0,n*k) for n,k in zip(sizes,self.kernel))
        dims=[v for pair in zip(sizes,self.kernel) for v in pair]
        a=x[(slice(None),*key,slice(None))].reshape(x.shape[0],*dims,x.shape[-1])
        for i in range(len(sizes)): a=a.mean(2*i+2)
        return a.reshape(x.shape[0],*sizes,x.shape[-1])
