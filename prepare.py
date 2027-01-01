"""Convert headerless CSV features to native input. Training labels occupy the final column."""
import argparse,numpy as np
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('csv',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--train',action='store_true')
p.add_argument('--scale',type=float,default=1)
args=p.parse_args()
a=np.loadtxt(args.csv,delimiter=',',dtype=np.float64,ndmin=2)
if args.train:
    labels=a[:,-1]
    if not ((labels>=0)&(labels<4096)&(labels==np.floor(labels))).all():p.error('Expected integer class IDs')
    a=a[:,:-1]
x=(a*args.scale).astype('<f4')
if not x.size or not np.isfinite(x).all() or len(x)>10000000 or x.shape[1]>65536:p.error('Invalid features')
with args.output.open('xb') as f:
    np.asarray(x.shape,dtype='<i4').tofile(f)
    x.tofile(f)
    if args.train:labels.astype('<i4').tofile(f)
