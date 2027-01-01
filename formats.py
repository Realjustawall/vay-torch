"""VayRetorch classifier IO and ONNX CPU inference. Inputs are float32 NumPy arrays."""
import argparse,ctypes as ct,struct
from pathlib import Path
import numpy as np

def weights(path):
    if path.suffix=='.vt':
        with path.open('rb') as f:
            tag,d,k=struct.unpack('<4sII',f.read(12))
            if tag!=b'VT01' or not 1<=d<=65536 or not 2<=k<=4096 or path.stat().st_size!=12+4*(d+1)*k:
                raise ValueError('Invalid VT01 checkpoint')
            if (d+1)*k<=16384:
                # Avoid setting up a memory mapping for tiny models.
                data=np.frombuffer(f.read(),dtype='<f4')
                if data.size!=(d+1)*k: raise ValueError('Short read')
            else:
                data=np.memmap(f,mode='r',offset=12,dtype='<f4')
        return data[:-k].reshape(k,d),data[-k:]
    if path.suffix=='.safetensors':
        from safetensors.numpy import load_file
        arrays=load_file(str(path))
    elif path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as f:
            arrays={key:f[key] for key in ('weight','bias')}
    else:raise ValueError('Expected .vt, .npz or .safetensors')
    w,b=arrays['weight'],arrays['bias']
    if w.dtype!=np.float32 or b.dtype!=np.float32 or w.ndim!=2 or b.shape!=(len(w),):
        raise ValueError('Expected float32 weight[K,D] and bias[K]')
    if not 2<=len(w)<=4096 or not 1<=w.shape[1]<=65536:raise ValueError('Invalid classifier dimensions')
    return w,b

def session(model,dll):
    dimensions=None
    def predict(inputs,chunk=128):
        if inputs.dtype!=np.float32 or inputs.ndim!=2 or not len(inputs) or chunk<1:raise ValueError('Expected nonempty float32 matrix')
        if dimensions is not None and inputs.shape[1]!=dimensions:raise ValueError('Feature count mismatch')
        outputs=np.empty(len(inputs),'i')
        for i in range(0,len(inputs),chunk):
            run(np.ascontiguousarray(inputs[i:i+chunk]),outputs[i:i+chunk])
        return outputs

    if model.suffix=='.onnx':
        import onnxruntime as rt
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=1
        opts.enable_cpu_mem_arena=False
        session=rt.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
        feature,=session.get_inputs()
        def run(x,out):
            scores=session.run(None,{feature.name:x})[0]
            if scores.ndim!=2 or scores.shape[0]!=len(x) or not np.isfinite(scores).all():raise ValueError('Expected finite class scores')
            out[:]=scores.argmax(axis=1)
    else:
        w,b=weights(model)
        dimensions=w.shape[1]
        raw=w if model.suffix=='.vt' else np.concatenate((w.ravel(),b))
        if model.suffix=='.vt' and b.ctypes.data!=w.ctypes.data+w.nbytes:raise ValueError('Unexpected offset')
        fn=ct.CDLL(str(dll.resolve())).vt_predict
        fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
        def run(x,out):
            if fn(raw.ctypes.data,x.ctypes.data,len(x),x.shape[1],len(w),out.ctypes.data):raise ValueError('Invalid inference')
    return predict

def infer(model,inputs,dll,chunk=128):
    return session(model,dll)(inputs,chunk)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','inputs','output'):p.add_argument(name,type=Path)
    p.add_argument('--dll',type=Path,default=Path(__file__).with_name('vaytorch.dll'))
    p.add_argument('--chunk',type=int,default=128)
    a=p.parse_args()
    outputs=infer(a.model,np.load(a.inputs,mmap_mode='r',allow_pickle=False),a.dll,a.chunk)
    with a.output.open('xb') as f:np.save(f,outputs,allow_pickle=False)
