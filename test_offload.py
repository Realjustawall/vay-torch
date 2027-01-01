import numpy as np
import tempfile
from pathlib import Path
from language import LM

def check():
    x=np.arange(32).reshape(2,16)
    device='aten:cuda:0'
    for compact in [False,True]:
        local,host=[LM(device,711,40,2,16,compact,True,offload=o) for o in [False,True]]
        for _ in range(3):
            np.testing.assert_allclose(local.train_step(x,x+1),host.train_step(x,x+1),atol=1e-6)
        for a,b in zip(local.params,host.params):
            np.testing.assert_allclose(a.data.cpu(),b.data.cpu(),atol=1e-6)
        assert all(v.device.type=='cpu' for pair in host.opt.states for v in pair)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'model.npz'
            host.save(file)
            restored=LM.load(file,device,training=True,offload=True)
            np.testing.assert_allclose(host.train_step(x,x+1),restored.train_step(x,x+1),atol=1e-6)
    print('Passed CUDA offload and resume')

if __name__=='__main__': check()
