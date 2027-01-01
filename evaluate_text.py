"""Held-out next-byte accuracy and cross entropy for a local text model."""
import hashlib,json,math,sys,time
from pathlib import Path
import psutil
from inference import TextSession
from language import batches,no_grad

def evaluate(path,corpus):
    raw=Path(corpus).read_bytes()
    count=correct=0
    total=0.
    with TextSession(path) as session,no_grad():
        model=session.model
        start=time.perf_counter()
        for x,y in batches(raw,model.config[-1],8,model.config[0],False):
            logits=model(x)
            total+=float(logits.ce(y).data)*y.size
            correct+=int((logits.data.argmax(-1)==y).sum())
            count+=y.size
        elapsed=time.perf_counter()-start
        if not count: raise ValueError('No complete test sequences')
        loss=total/count
        mem=psutil.Process().memory_info()
        return dict(model=Path(path).name,bytes=Path(path).stat().st_size,
                    corpus=hashlib.sha256(raw).hexdigest(),targets=count,correct=correct,
                    accuracy=correct/count,loss=loss,perplexity=math.exp(loss),
                    seconds=elapsed,peak_bytes=getattr(mem,'peak_wset',None))

if __name__=='__main__':
    print(json.dumps(evaluate(*sys.argv[1:]),indent=2))
