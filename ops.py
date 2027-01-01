"""Real tensor operators with first-order adjoints."""
import numpy as np
from tensor import Tensor

def fft(x,inverse=False):
    """Orthonormal complex FFT on the penultimate axis, (..., n, 2) real/imag pairs."""
    if len(x.shape)<2 or x.shape[-1]!=2 or x.shape[-2]<1:
        raise ValueError('Expected (..., length, 2)')
    xp=x.xp
    def apply(a,reverse):
        z=a[...,0]+1j*a[...,1]
        if x.device.startswith('aten:'):
            out=(xp.fft.ifft if reverse else xp.fft.fft)(z,norm='ortho')
            return xp.stack((out.real,out.imag),dim=-1).to(a.dtype)
        out=(xp.fft.ifft if reverse else xp.fft.fft)(z,norm='ortho')
        return xp.stack((out.real,out.imag),axis=-1).astype(a.dtype)
    return Tensor(apply(x.data,inverse),edges=[(x,lambda g:apply(g,not inverse))])

def sparse_mm(indices,values,shape,dense):
    """COO times a dense matrix. Repeated entries accumulate without densifying."""
    if len(shape)!=2 or len(dense.shape)!=2 or shape[1]!=dense.shape[0]:
        raise ValueError('Shape mismatch')
    if values.device!=dense.device or values.dtype!=dense.dtype:
        raise ValueError('Device or dtype mismatch')
    ij=np.asarray(indices)
    if ij.dtype.kind not in 'iu' or ij.shape!=(2,values.shape[0]) or len(values.shape)!=1:
        raise ValueError('Expected a pair of integer index arrays')
    if np.any(ij<0) or np.any(ij>=np.asarray(shape)[:,None]):
        raise ValueError('Index outside matrix')
    xp=values.xp
    r,c=xp.asarray(ij.astype(np.int64))
    def scatter(n,idx,rows):
        if values.device.startswith('aten:'):
            return rows.new_zeros((n,rows.shape[1])).index_add_(0,idx,rows)
        result=xp.zeros((n,rows.shape[1]),dtype=rows.dtype)
        xp.add.at(result,idx,rows)
        return result
    out=scatter(shape[0],r,dense.data[c]*values.data[:,None])
    return Tensor(out,edges=[
        (values,lambda g:(g[r]*dense.data[c]).sum(1)),
        (dense,lambda g:scatter(shape[1],c,g[r]*values.data[:,None]))])

def solve(matrix,rhs):
    """Solve a square, nonbatched real linear system with matrix RHS."""
    if len(matrix.shape)!=2 or matrix.shape[0]!=matrix.shape[1] or len(rhs.shape)!=2:
        raise ValueError('Expected square matrix and matrix RHS')
    if matrix.device!=rhs.device or matrix.dtype!=rhs.dtype or rhs.shape[0]!=matrix.shape[0]:
        raise ValueError('Incompatible RHS')
    fn=matrix.xp.linalg.solve
    y=fn(matrix.data,rhs.data)
    def pull(g): return fn(matrix.data.T,g)
    return Tensor(y,edges=[(matrix,lambda g:-pull(g)@y.T),(rhs,pull)])
