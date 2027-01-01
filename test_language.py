import tempfile
from pathlib import Path
import numpy as np
from language import LM, initial, forward, no_grad, batches

def check(device='cpu'):
    import torch
    model=LM(device,711,40,2,16)
    x=np.array([[1,2,2,4],[4,4,2,1]])
    y=x[:,::-1].copy()
    params=[torch.tensor(a,requires_grad=True) for a in initial(*model.config)]
    mask=torch.full((16,16),-float('inf')).triu(1)
    z=forward(params,torch.tensor(x),mask,True)
    ref=torch.nn.functional.cross_entropy(z.reshape(-1,256),torch.tensor(y).reshape(-1))
    ref.backward()
    loss=model(x).ce(model.xp.asarray(y))
    loss.backward()
    host=lambda a:a if device=='cpu' else (a.cpu().numpy() if device.startswith('aten:') else a.get())
    np.testing.assert_allclose(float(loss.data),ref.item(),rtol=1e-5)
    for p,q in zip(model.params,params):
        np.testing.assert_allclose(host(p.grad),q.grad.numpy(),atol=2e-5,rtol=1e-4)
        p.grad=None
    with no_grad():
        np.testing.assert_allclose(host(model(x).data[:,:2]),host(model(x[:,:2]).data),atol=1e-5)
    model.train_step(x,y)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'resume.npz'
        model.save(path)
        restored=LM.load(path,device,True)
        np.testing.assert_allclose(model.train_step(x,y),restored.train_step(x,y),rtol=1e-5)
        for p,q in zip(model.params,restored.params):
            np.testing.assert_allclose(host(p.data),host(q.data),atol=1e-5)
    for train in (True,False):
        for a,b in batches(bytes(range(200)),4,3,711,train):
            assert (b==a+1).all()
            assert (b.max()<180 if train else a.min()>=180)
    print('Passed',device)

if __name__=='__main__':
    import sys
    check(*sys.argv[1:])
