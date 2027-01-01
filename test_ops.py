import numpy as np
from tensor import Tensor,backend
from ops import fft,solve,sparse_mm

def check(device='cpu'):
    xp=backend(device)
    def variable(a): return Tensor(xp.asarray(np.array(a,dtype='f')),True)
    def host(a): return a if device=='cpu' else a.cpu().numpy()
    a=variable([[4,2],[1,3]])
    b=variable([[1,2],[3,4]])
    y=solve(a,b)
    seed=xp.asarray(np.ones((2,2),'f'))
    y.backward(seed)
    np.testing.assert_allclose(host(a.data)@host(y.data),host(b.data),atol=1e-5)
    np.testing.assert_allclose(host(a.data).T@host(b.grad),1,atol=1e-5)
    np.testing.assert_allclose(host(a.grad),-host(b.grad)@host(y.data).T,atol=1e-5)
    v=variable([1,2,3])
    b.grad=None
    z=sparse_mm([[0,0,1],[1,1,0]],v,(2,2),b)
    z.backward(seed)
    np.testing.assert_allclose(host(z.data),[[9,12],[3,6]])
    np.testing.assert_allclose(host(v.grad),[7,7,3])
    np.testing.assert_allclose(host(b.grad),3)
    x=variable(np.arange(30).reshape(3,5,2))
    out=fft(fft(x),True)
    out.backward(x.data)
    np.testing.assert_allclose(host(out.data),host(x.data),atol=1e-5)
    np.testing.assert_allclose(host(x.grad),host(x.data),atol=1e-5)
    print('passed',device)

if __name__=='__main__':
    import sys
    check(*sys.argv[1:])
