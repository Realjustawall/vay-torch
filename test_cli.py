import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve()
a=np.loadtxt(root/'digits.csv.gz',delimiter=',',dtype='f')
a=a[np.random.default_rng(114).permutation(len(a))]
with tempfile.TemporaryDirectory(prefix='vt test ') as folder:
    d=Path(folder)
    for name,rows in [('train',a[:1437]),('test',a[1437:])]:
        with (d/name).open('wb') as f:
            np.asarray([len(rows),64],dtype='<i4').tofile(f)
            (rows[:,:-1]/16).astype('<f4').tofile(f)
            if name=='train':rows[:,-1].astype('<i4').tofile(f)
    def run(*args,fail=False):
        result=subprocess.run([root/'vay.exe','torch',*args],timeout=10)
        assert (result.returncode!=0)==fail
    run('train',d/'train',d/'model.vt','10','32','12','0.15')
    run('train',d/'train',d/'model.vt','10','32','12','0.15',fail=True)
    assert (d/'model.vt').read_bytes()==(root/'digits.vt').read_bytes()
    run('predict',d/'test',d/'model.vt',d/'labels')
    assert np.fromfile(d/'labels','<i4').tolist()==json.loads((root/'bench.json').read_text())['vt']['labels']
    run('train',d/'train',d/'bad.vt','5','32','12','0.15',fail=True)
    assert not (d/'bad.vt').exists()
    print('CLI training, prediction, invalid labels, spaced paths and output protection passed')
