"""Train on raw UTF-8 text or source code and resume at a deterministic batch."""
import argparse
import hashlib
import json
from pathlib import Path
from language import LM, batches, np, no_grad

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('data',type=Path)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('--device',default='cpu')
    cli.add_argument('--steps',type=int,default=100)
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--recompute',action='store_true')
    cli.add_argument('--compact',action='store_true')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--prompt',default='ROMEO:')
    args=cli.parse_args()
    if min(args.batch,args.steps)<1 or args.data.stat().st_size<650: cli.error('Need positive sizes and >=650 bytes')
    raw=np.memmap(args.data,dtype=np.uint8,mode='r')
    digest=hashlib.sha256()
    with args.data.open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):
            digest.update(chunk)
    signature=digest.hexdigest()
    if args.resume:
        with np.load(args.checkpoint,allow_pickle=False) as f:
            if str(f['dataset'])!=signature or int(f['batch'])!=args.batch:
                cli.error('Data or batch size changed')
        model=LM.load(args.checkpoint,args.device,training=True)
    else:
        if args.checkpoint.exists(): cli.error('Choose a new checkpoint or use --resume')
        model=LM(args.device,compact=args.compact)
    model.recompute=args.recompute
    seed,_,_,length=model.config
    per_epoch=((len(raw)*9//10-1)//length+args.batch-1)//args.batch
    step=model.opt.step_id if model.opt else 0
    end=step+args.steps
    while step<end:
        epoch,skip=divmod(step,per_epoch)
        for i,(x,y) in enumerate(batches(raw,length,args.batch,seed+epoch,True)):
            if i<skip: continue
            loss=model.train_step(x,y)
            if not np.isfinite(loss): raise FloatingPointError('Non-finite loss')
            step+=1
            if step%100==0 or step==end:
                model.save(args.checkpoint,signature,args.batch)
                print(json.dumps(dict(step=step,train_loss=loss)),flush=True)
            if step==end: break
    model.opt=None
    total=n=0
    with no_grad():
        for x,y in batches(raw,length,args.batch,seed,False):
            total+=float(model(x).ce(model.xp.asarray(y)).data)*y.size
            n+=y.size
    print(json.dumps(dict(test_loss=total/n,perplexity=np.exp(total/n),sample=model.generate(args.prompt,80))))

if __name__=='__main__': main()
