"""Check resumed CLI weights against uninterrupted training across a partial batch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import numpy as np
import train_text
from language import LM

def check():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        data=root/'text'
        data.write_bytes(bytes(range(256))*4)
        def invoke(name,*args):
            argv=['train_text',str(data),str(root/name),'--batch','7',*args]
            with patch.object(sys,'argv',argv):
                train_text.main()
        shape=['--width','40','--layers','2','--length','16']
        invoke('first.npz','--steps','4','--compact',*shape)
        invoke('whole.npz','--steps','13','--compact',*shape)
        before=(root/'first.npz').read_bytes()
        invoke('resume.npz','--epochs','1','--resume-from',str(root/'first.npz'))
        assert before==(root/'first.npz').read_bytes()
        with np.load(root/'whole.npz') as a,np.load(root/'resume.npz') as b:
            assert set(a.files)==set(b.files)
            for k in a.files: np.testing.assert_array_equal(a[k],b[k])
        data.write_bytes(bytes(reversed(data.read_bytes())))
        try: invoke('resume.npz','--resume','--epochs','1')
        except SystemExit as exc: assert exc.code==2
        else: raise AssertionError('Accepted changed corpus')

if __name__=='__main__': check()
