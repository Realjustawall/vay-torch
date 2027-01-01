import numpy as np
import torch
from torch.nn import functional as F
from layers import ConvND,AveragePoolND,Tensor,backend

def check(device):
    rng=np.random.default_rng(711)
    def host(x): return x if device=='cpu' else x.cpu().numpy()
    for rank in (1,2,3):
        kernel=(2,)*rank
        conv=ConvND(2,4,kernel,rng,device,stride=2)
        x=Tensor(backend(device).asarray(rng.normal(size=(2,*(10,)*rank,2)).astype('f')),True)
        out=AveragePoolND(kernel)(conv(x))
        out.backward(out.data)
        a,w,b=[torch.tensor(host(p.data),requires_grad=True) for p in [x,*conv.params]]
        y=getattr(F,f'conv{rank}d')(a.movedim(-1,1),w.permute(rank+1,rank,*range(rank)),b,stride=2)
        ref=getattr(F,f'avg_pool{rank}d')(y,kernel).movedim(1,-1)
        ref.backward(ref.detach())
        np.testing.assert_allclose(host(out.data),ref.detach().numpy(),atol=1e-5)
        for p,q in zip([x,*conv.params],[a,w,b]):
            np.testing.assert_allclose(host(p.grad),q.grad.numpy(),atol=2e-5)
    print('Passed spatial',device)

if __name__=='__main__':
    import sys
    check(sys.argv[1] if len(sys.argv)>1 else 'cpu')
