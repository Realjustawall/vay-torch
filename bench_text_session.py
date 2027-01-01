"""Measure fresh-process model open, first byte and repeated decoding."""
import hashlib,json,statistics,subprocess,sys,time
from pathlib import Path

def worker(path):
    import psutil
    from inference import TextSession
    process=psutil.Process()
    t=time.perf_counter()
    with TextSession(path) as session:
        initial=process.memory_info().rss
        gen=session.model.decode(b'ROMEO:',64)
        first=next(gen)
        first_ms=1000*(time.perf_counter()-t)
        ids=bytes([first,*gen])
        samples=[]
        for _ in range(3):
            start=time.perf_counter()
            repeated=bytes(session.model.decode(b'ROMEO:',64))
            samples.append(time.perf_counter()-start)
            if ids!=repeated: raise RuntimeError('Greedy generation changed')
        mem=process.memory_info()
        return dict(bytes=path.stat().st_size,open_ms=session.open_ms,
                    open_through_first_byte_ms=first_ms,rss_at_open=initial,
                    peak_bytes=mem.peak_wset if hasattr(mem,'peak_wset') else None,
                    warm_bytes_s=64/statistics.median(samples),
                    sha256=hashlib.sha256(ids).hexdigest())

if __name__=='__main__':
    if sys.argv[1]=='--worker':
        print(json.dumps(worker(Path(sys.argv[2]))))
    else:
        results=[]
        for path in sys.argv[1:]:
            start=time.perf_counter()
            output=subprocess.check_output([sys.executable,'-B',__file__,'--worker',path])
            record=json.loads(output)
            record['whole_worker_s']=time.perf_counter()-start
            record['file']=Path(path).name
            results.append(record)
        if len({r['sha256'] for r in results})!=1: raise RuntimeError('Output mismatch')
        print(json.dumps(results,indent=2))
