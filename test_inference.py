"""Independent checkpoint and command-line regression checks."""
import tempfile
import subprocess
import sys
from pathlib import Path
import numpy as np
from inference import LM, TextSession, export, mapped

def check():
    with tempfile.TemporaryDirectory() as root:
        folder=Path(root)
        source=folder/'train.npz'
        target=folder/'text.vlm'
        model=LM('cpu',711,40,2,8,compact=True)
        x=np.arange(16).reshape(2,8)
        model.train_step(x,x+1)
        model.save(source)
        export(source,target)
        assert target.stat().st_size==64+sum(p.data.nbytes for p in model.params)
        a,b=TextSession(source),TextSession(target)
        for p,q in zip(model.params,b.model.params):
            np.testing.assert_array_equal(p.data,q.data)
            assert not q.data.flags.writeable
        for prompt in ['a','abcd','abcdefgh','longer than the context','سلام']:
            for temp,k in [(0.,0),(.8,12)]:
                expected=a.complete(prompt,17,temp,k)
                assert expected==b.complete(prompt,17,temp,k)
                assert expected==b.complete(prompt,17,temp,k)
            assert b.complete(prompt,12)==b.complete(prompt,12,1.,1)
        del q
        b.close()
        target.rename(folder/'renamed.vlm').rename(target)
        try: export(source,target)
        except FileExistsError: pass
        else: raise AssertionError('Overwrote model')
        quantized=folder/'q.vlm'
        export(source,quantized,int8=True)
        assert quantized.stat().st_size<target.stat().st_size
        with TextSession(quantized) as qsession:
            for param,packed in zip(model.params[2:],qsession.model.params[2:]):
                error=np.abs(param.data-packed.values*packed.scale)
                assert np.all(error<=packed.scale*.501)
            assert qsession.complete('a',16)==qsession.complete('a',16)
            del packed
        invalid=folder/'invalid.vlm'
        for raw in (b'',target.read_bytes()[:-1],target.read_bytes()+b'x'):
            invalid.write_bytes(raw)
            try: mapped(invalid)
            except ValueError: pass
            else: raise AssertionError('Accepted damaged model')
        cli=Path(__file__).with_name('retorch.py')
        command=[sys.executable,'-B',str(cli),str(target),'--interactive','--tokens','8']
        proc=subprocess.run(command,input=b'first\nsecond\n/exit\n',capture_output=True,timeout=30)
        assert not proc.returncode,proc.stderr
        assert proc.stdout.count(b'> ')>=3
        print('VLM1 export, sampling, read-only mapping and session checks passed')

if __name__=='__main__': check()
