"""Optional ATen array operations for VayTorch's own backward pass."""
import torch
import numpy as np

class Accelerator:
    def __init__(self,device):
        self.device=torch.device(device[5:])
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.cuda.set_device(self.device)
    def asarray(self,a,dtype=None):
        return torch.as_tensor(a,dtype=dtype,device=self.device)
    def arange(self,n): return torch.arange(n,device=self.device)
    def full(self,shape,value,dtype):
        return torch.full(shape,value,dtype=torch.float32,device=self.device)
    def maximum(self,a,b): return a.clamp_min(b)
    def scatter(self,a,key,v):
        a.index_add_(0,key.flatten(),v.reshape(-1,a.shape[-1]))
    def __getattr__(self,name): return getattr(torch,name)

def host(a):
    if isinstance(a,(np.ndarray,np.generic)): return a
    return a.cpu().numpy() if isinstance(a,torch.Tensor) else a.get()
