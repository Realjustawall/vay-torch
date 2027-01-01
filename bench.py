"""Use the same Python, inputs, order and optimizer. Run each framework in a separate process."""
import ctypes as ct,hashlib,json,os,statistics,subprocess,sys,time,tempfile
from pathlib import Path
import numpy as np
import psutil
root=Path(sys.argv[1]).resolve()
data=root/'digits.csv.gz'
assert hashlib.sha256(data.read_bytes()).hexdigest()=='09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22'
a=np.loadtxt(data,delimiter=',',dtype=np.float32)
a=a[np.random.default_rng(114).permutation(len(a))]
x=np.ascontiguousarray(a[:,:-1]/16)
y=a[:,-1].astype('i')
n=1437
test=x[n:]
batch=32
epochs=12
lr=.15
if len(sys.argv)==2:
    results={}
    for mode in ['vt','torch']:
        raw=subprocess.check_output([sys.executable,'-B',__file__,root,mode],timeout=180)
        results[mode]=json.loads(raw)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        d=Path(folder)
        for file,features in [('train',x[:n]),('test',test)]:
            with (d/file).open('wb') as f:
                np.asarray(features.shape,dtype='<i4').tofile(f)
                features.tofile(f)
                if file=='train':y[:n].tofile(f)
        exe=root/'vaytorch.exe'
        subprocess.run([exe,'train',d/'train',d/'model','10',str(batch),str(epochs),str(lr)],check=True)
        subprocess.run([exe,'predict',d/'test',d/'model',d/'answers'],check=True)
        assert np.array_equal(np.fromfile(d/'answers',dtype='i'),results['vt']['labels'])
        assert (d/'model').read_bytes()[12:]==(root/'vt.bin').read_bytes()
        (root/'digits.vt').write_bytes((d/'model').read_bytes())
        (d/'bad').write_bytes((d/'model').read_bytes()[:-1])
        assert subprocess.run([exe,'predict',d/'test',d/'bad',d/'badout']).returncode!=0
    diff=np.max(np.abs(np.fromfile(root/'vt.bin','f')-np.fromfile(root/'torch.bin','f')))
    assert diff<1e-4 and results['vt']['labels']==results['torch']['labels']
    results['max_abs_weight_delta']=float(diff)
    print(json.dumps(results,indent=2))
    raise SystemExit
mode=sys.argv[2]
if mode=='vt':
    lib=ct.CDLL(str(root/'vaytorch.dll'))
    ptr=ct.c_void_p
    lib.vt_train.argtypes=[ptr,ptr,ptr]+[ct.c_int]*5+[ct.c_float]
    lib.vt_predict.argtypes=[ptr,ptr,ct.c_int,ct.c_int,ct.c_int,ptr]
    w=np.zeros(650,'f')
    out=np.empty(len(test),'i')
    def reset():w.fill(0)
    def train():
        if lib.vt_train(w.ctypes.data,x.ctypes.data,y.ctypes.data,n,64,10,batch,epochs,lr):raise ValueError()
    def predict():
        if lib.vt_predict(w.ctypes.data,test.ctypes.data,len(test),64,10,out.ctypes.data):raise ValueError()
        return out
    version='VT01'
else:
    import torch
    torch.set_num_threads(1)
    version=torch.__version__
    tx=torch.from_numpy(x)
    ty=torch.from_numpy(y).long()
    net=torch.nn.Linear(64,10)
    opt=torch.optim.SGD(net.parameters(),lr=lr)
    batches=[(tx[i:min(n,i+batch)],ty[i:min(n,i+batch)]) for i in range(0,n,batch)]
    def reset():
        with torch.no_grad():
            net.weight.zero_()
            net.bias.zero_()
    def train():
        for _ in range(epochs):
            for rows,labels in batches:
                opt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(net(rows),labels).backward()
                opt.step()
    inputs=tx[n:]
    @torch.inference_mode()
    def predict():return net(inputs).argmax(1)
report=dict(version=version)
for label,fn,loops in [('train',train,1),('predict',predict,200)]:
    samples=[]
    for i in range(31):
        if label=='train':reset()
        t=time.perf_counter_ns()
        for _ in range(loops):fn()
        samples.append((time.perf_counter_ns()-t)/1e6/loops)
    report[label]=dict(ms=samples,median=statistics.median(samples[1:]),p95=sorted(samples[1:])[28])
pred=np.asarray(predict())
report.update(labels=pred.tolist(),correct=int((pred==y[n:]).sum()))
m=psutil.Process().memory_info()
report.update(rss=m.rss,peak=m.peak_wset,private=m.private)
if mode=='torch':w=np.concatenate([p.detach().numpy().flatten() for p in net.parameters()])
w.tofile(root/(mode+'.bin'))
print(json.dumps(report))
