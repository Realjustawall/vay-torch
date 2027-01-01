from layers import *
import torch

def test_layers():
    rng=np.random.default_rng(71)
    for kind,reference in [('sgd',torch.optim.SGD),('adam',torch.optim.Adam),
                           ('adagrad',torch.optim.Adagrad),('rmsprop',torch.optim.RMSprop)]:
        p=Tensor(np.ones((4,5),'f'),True)
        q=torch.tensor(p.data,requires_grad=True)
        opt=Optimizer([p],kind)
        ref=reference([q],lr=.01)
        for _ in range(5):
            p.grad=rng.normal(size=p.shape).astype('f')
            q.grad=torch.tensor(p.grad)
            opt.step()
            ref.step()
            np.testing.assert_allclose(p.data,q.detach().numpy(),atol=1e-6)
    model=Sequential(RNN(3,5,rng),LayerNorm(5),Dropout(.1,rng),Linear(5,2,rng))
    output=model(Tensor(rng.normal(size=(4,8,3)).astype('f')))
    mse(output,0).backward()
    assert all(p.grad.shape==p.shape and np.isfinite(p.grad).all() for p in model.params)
    print('Optimizer and recurrent tests passed')

if __name__=='__main__': test_layers()
