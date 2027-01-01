import json,sys,tempfile
from pathlib import Path
import numpy as np
from onnx import helper as h,TensorProto as T,numpy_helper as nh,save,checker
from safetensors.numpy import save_file
from formats import weights,infer
root=Path(sys.argv[1])
vt=root/'digits.vt'
w,b=weights(vt)
a=np.loadtxt(root/'digits.csv.gz',delimiter=',',dtype='f')
x=a[np.random.default_rng(114).permutation(len(a))[1437:],:-1]/16
expected=json.loads((root/'bench.json').read_text())['vt']['labels']
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    np.savez(d/'model.npz',weight=w,bias=b)
    save_file({'weight':w,'bias':b},str(d/'model.safetensors'))
    graph=h.make_graph([h.make_node('Gemm',['x','w','b'],['y'],transB=1)],'digits',
        [h.make_tensor_value_info('x',T.FLOAT,[None,64])],[h.make_tensor_value_info('y',T.FLOAT,[None,10])],
        [nh.from_array(w,'w'),nh.from_array(b,'b')])
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=9)
    checker.check_model(model)
    save(model,d/'model.onnx')
    for path in [vt,d/'model.npz',d/'model.safetensors',d/'model.onnx']:
        for chunk in (1,127,360):
            assert infer(path,x,root/'vaytorch.dll',chunk).tolist()==expected
        print(path.suffix,'passed')
