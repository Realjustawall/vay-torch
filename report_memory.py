"""Summarize the fixed 100-step paired experiment, using decimal MB."""
import json
from pathlib import Path

root=Path(__file__).parent/'evidence'
def read(name):
    return json.loads((root/(name+'.json')).read_bytes())

rows=['repeat-cpu','stream-cpu','exact-cpu','lowram-cpu','lm-torch',
      'repeat-vay-0','stream-gpu','compact-gpu','lowram-gpu','repeat-torch-0']
reference=read(rows[0])
print('|Run|Peak RAM MB|Pool MB|Top-1 %|Loss|Perplexity|')
print('|---|---:|---:|---:|---:|---:|')
for name in rows:
    r=read(name)
    for key in ('seed','steps','batch','length','parameters','sha256'):
        assert r[key]==reference[key],key
    assert r['test']['tokens']==111488
    if name in ('stream-cpu','exact-cpu'):
        for key in ('losses','loss','accuracy','perplexity','sample'):
            if r[key]!=reference[key]: print('Mismatch',name,key)
    print(f"|{name}|{r['decode']['process_peak']/1e6:.1f}|{r.get('pool_bytes',0)/1e6:.1f}|"
          f"{100*r['accuracy']:.4f}|{r['loss']:.6f}|{r['perplexity']:.4f}|")
