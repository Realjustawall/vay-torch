import tempfile
from pathlib import Path
import numpy as np
from language import LM,AdamW

def check(device='cpu'):
    x=np.array([[0,1,1,3],[0,2,3,1]])
    y=x[:,::-1].copy()
    for compact in [False,True]:
        def make(): return LM(device,711,40,3,16,compact)
        reference,stream,replay=make(),make(),make()
        replay.recompute=True
        opt=AdamW(reference.params,compact=compact)
        opt.kernel=None
        def host(a): return a if device=='cpu' else a.cpu().numpy()
        for i in range(4):
            loss=reference(x).ce(reference.xp.asarray(y))
            loss.backward()
            opt.step()
            for candidate in [stream,replay]:
                np.testing.assert_allclose(candidate.train_step(x,y),float(loss.data),atol=1e-5)
                for a,b in zip(candidate.params,reference.params):
                    assert a.grad is None
                    np.testing.assert_allclose(host(a.data),host(b.data),rtol=0,atol=0 if device=='cpu' else 1e-5)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'state.npz'
            replay.save(path)
            restored=LM.load(path,device,True)
            assert restored.compact==compact
            np.testing.assert_allclose(restored.train_step(x,y),replay.train_step(x,y),atol=1e-5)
        from tensor import no_grad
        ids=list(b'abc')
        with no_grad():
            for token in replay.decode(ids,24):
                assert token==int(replay(replay.xp.asarray([ids[-16:]])).data[0,-1].argmax())
                ids.append(token)
        print('passed',device,compact)

if __name__=='__main__':
    import sys
    check(*sys.argv[1:])
