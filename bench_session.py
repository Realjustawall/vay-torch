"""VT01 session microbenchmark. First call excludes interpreter/import time."""
from pathlib import Path
import sys,time,statistics,json,psutil
import numpy as np
from formats import session
p=Path(sys.argv[1])
dll=p/'vaytorch.dll'
x=np.ones((1,64),'f')
def load(): return session(p/'digits.vt',dll)
start=time.perf_counter_ns()
predict=load()
first=predict(x)
report={'first_open_and_predict_ms':(time.perf_counter_ns()-start)/1e6}
for name,fn in [('reopen',lambda:load()(x)),('resident',lambda:predict(x))]:
    samples=[]
    for i in range(1000):
        start=time.perf_counter_ns()
        result=fn()
        samples.append((time.perf_counter_ns()-start)/1e6)
        assert np.array_equal(result,first)
    report[name]=dict(median_ms=statistics.median(samples),p95_ms=sorted(samples)[949])
report['peak_rss']=psutil.Process().memory_info().peak_wset
print(json.dumps(report,indent=2))
