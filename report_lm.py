import json
from pathlib import Path
from statistics import median
root=Path(__file__).parent/'evidence'
for label,files in [('CPU Vay',['repeat-cpu.json']),('CPU Torch',['lm-torch.json']),
                    ('GPU Vay',sorted(root.glob('repeat-vay-*.json'))),
                    ('GPU Torch',sorted(root.glob('repeat-torch-*.json')))]:
    runs=[json.loads((root/f).read_bytes()) for f in files]
    assert all(r['parameters']==29859840 and r['steps']==100 and
        r['sha256']=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
        and r['test']['tokens']==111488 for r in runs)
    print(label, len(runs))
    for key in ['train.seconds','test.seconds','decode.tokens_s','train.cpu_seconds',
                'decode.process_peak','pool_bytes','accuracy','loss','perplexity']:
        a,_,b=key.partition('.')
        vals=[r[a][b] if b else r.get(a,0) for r in runs]
        print(key,round(median(vals),6))
