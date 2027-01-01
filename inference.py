"""Inference-only VayTorch byte models. Trusted local files only."""
from pathlib import Path
import codecs
import math
import struct
import time
import numpy as np
from language import LM, layout

HEADER=struct.Struct('<4sQIII40x')

def export(checkpoint,destination,int8=False):
    """Stream one matrix at a time and omit optimizer state."""
    destination=Path(destination)
    with np.load(checkpoint,allow_pickle=False) as src:
        config=tuple(map(int,src['config']))
        validate(config)
        with destination.open('xb') as out:
            try:
                out.write(HEADER.pack(b'VLQ1' if int8 else b'VLM1',*config))
                for i,shape in enumerate(layout(*config[1:])):
                    w=src[f'arr_{i}']
                    if w.shape!=shape or w.dtype!=np.float32 or not np.isfinite(w).all():
                        raise ValueError('Invalid weights')
                    if int8 and i>=2:
                        scale=np.max(np.abs(w),axis=0)/127
                        scale[scale==0]=1
                        scale.astype('<f4',copy=False).tofile(out)
                        np.rint(w/scale).clip(-127,127).astype('i1').tofile(out)
                    else:
                        w.astype('<f4',copy=False).tofile(out)
            except BaseException:
                out.close()
                destination.unlink(missing_ok=True)
                raise

def validate(config):
    seed,width,layers,length=config
    if not (0<=seed<2**64 and 0<width<=65536 and width%10==0 and
            0<layers<=512 and 0<length<=8192):
        raise ValueError('Unsupported VLM1 configuration')

class PackedMatrix:
    def __init__(self,values,scale):
        self.values=values
        self.scale=scale
        self.shape=values.shape

    def project(self,rows):
        # Only a single projection is expanded, never the entire network.
        return rows @ (self.values*self.scale)

def mapped(path):
    with Path(path).open('rb') as f:
        data=f.read(HEADER.size)
        if len(data)!=HEADER.size: raise ValueError('Truncated VLM1 file')
        magic,*config=HEADER.unpack(data)
        if magic not in (b'VLM1',b'VLQ1'): raise ValueError('Expected VLM1 or VLQ1')
        validate(config)
        shapes=list(layout(*config[1:]))
        packed=magic==b'VLQ1'
        size=HEADER.size
        for i,(n,m) in enumerate(shapes):
            size+=n*m+4*m if packed and i>=2 else 4*n*m
        if f.seek(0,2)!=size: raise ValueError('Invalid model length')
        raw=np.memmap(f,mode='r',dtype='u1')
    params=[]
    offset=HEADER.size
    from tensor import Tensor
    for i,shape in enumerate(shapes):
        n,m=shape
        if packed and i>=2:
            scale=np.frombuffer(raw,dtype='<f4',count=m,offset=offset)
            if not np.isfinite(scale).all() or (scale<=0).any():
                raise ValueError('Invalid quantization scale')
            offset+=4*m
            values=np.frombuffer(raw,dtype='i1',count=n*m,offset=offset).reshape(shape)
            params.append(PackedMatrix(values,scale))
            offset+=n*m
        else:
            w=np.frombuffer(raw,dtype='<f4',count=n*m,offset=offset).reshape(shape)
            params.append(Tensor(w))
            offset+=4*n*m
    model=ReadOnlyLM(config,params)
    return model

class ReadOnlyLM(LM):
    def __init__(self,config,params):
        self.params=params
        self.config=tuple(config)
        self.xp=np
        self.mask=np.triu(np.full((config[-1],config[-1]),-np.inf,dtype='f'),1)
        self.opt=None

    def train_step(self,*args,**kwargs):
        raise RuntimeError('Training requires the original checkpoint')

    def save(self,*args,**kwargs):
        raise RuntimeError('Inference weights are read-only')

class TextSession:
    def __init__(self,path,device='cpu'):
        start=time.perf_counter()
        if Path(path).suffix.lower()=='.vlm':
            if device!='cpu': raise ValueError('VLM1 maps weights on CPU. Use NPZ on GPU.')
            self.model=mapped(path)
        else:
            self.model=LM.load(path,device)
        self.open_ms=1000*(time.perf_counter()-start)

    def close(self):
        self.model=None

    def __enter__(self):
        if self.model is None: raise RuntimeError('Closed session')
        return self

    def __exit__(self,*exc):
        self.close()

    def stream(self,prompt,count,temperature=0.,top_k=0,seed=711):
        if self.model is None: raise RuntimeError('Closed session')
        decoder=codecs.getincrementaldecoder('utf8')(errors='replace')
        for token in self.model.decode(prompt.encode(),count,temperature,top_k,seed):
            chunk=decoder.decode(bytes([token]))
            if chunk: yield chunk
        tail=decoder.decode(b'',final=True)
        if tail: yield tail

    def complete(self,*args,**kwargs):
        return ''.join(self.stream(*args,**kwargs))
