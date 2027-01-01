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
