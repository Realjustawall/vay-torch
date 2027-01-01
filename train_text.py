"""Train on raw UTF-8 text or source code and resume at a deterministic batch."""
import argparse
import hashlib,time
import json
from pathlib import Path
from language import LM, batches, np, no_grad, memory_plan

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('data',type=Path)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('--device',default='cpu')
    duration=cli.add_mutually_exclusive_group()
    duration.add_argument('--steps',type=int)
    duration.add_argument('--epochs',type=int)
    cli.add_argument('--save-every',type=int,default=0)
    cli.add_argument('--width',type=int)
    cli.add_argument('--layers',type=int)
    cli.add_argument('--length',type=int)
    cli.add_argument('--plan',action='store_true',help='Estimate persistent storage without allocating weights')
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--recompute',action='store_true')
    cli.add_argument('--offload',action='store_true')
    cli.add_argument('--compact',action='store_true')
    resume=cli.add_mutually_exclusive_group()
    resume.add_argument('--resume',action='store_true')
    resume.add_argument('--resume-from',type=Path)
    cli.add_argument('--prompt',default='ROMEO:')
    args=cli.parse_args()
    options=dict(width=args.width,layers=args.layers,length=args.length)
    shape={k:v for k,v in options.items() if v is not None}
    if (args.resume or args.resume_from) and (shape or args.plan):
        cli.error('Resume uses the saved architecture')
    try: plan=memory_plan(compact=args.compact,**shape)
    except ValueError as error: cli.error(str(error))
    if args.plan:
        print(json.dumps(plan))
        return
    if args.steps is None and args.epochs is None: args.steps=100
    if args.save_every<0 or not args.prompt: cli.error('Invalid save interval or prompt')
    if min(args.batch,args.steps if args.steps is not None else args.epochs)<1 or args.data.stat().st_size<650: cli.error('Need positive sizes and >=650 bytes')
    raw=np.memmap(args.data,dtype=np.uint8,mode='r')
    digest=hashlib.sha256()
    with args.data.open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):
            digest.update(chunk)
    signature=digest.hexdigest()
    if args.offload and not args.device.startswith('aten:cuda:'): cli.error('Offload requires aten:cuda:N')
    if args.resume or args.resume_from:
        source=args.resume_from or args.checkpoint
        if args.resume_from and args.checkpoint.exists(): cli.error('Use a new checkpoint destination')
        with np.load(source,allow_pickle=False) as f:
            if str(f['dataset'])!=signature or int(f['batch'])!=args.batch:
                cli.error('Data or batch size changed')
        model=LM.load(source,args.device,training=True,offload=args.offload)
        if model.opt is None: cli.error('No optimizer state to resume')
        if args.compact and not model.compact: cli.error('Precision is fixed by the checkpoint')
    else:
        if args.checkpoint.exists(): cli.error('Choose a new checkpoint or use --resume')
        if len(raw)-len(raw)*9//10<=shape.get('length',64): cli.error('Test split shorter than context')
        model=LM(args.device,compact=args.compact,offload=args.offload,**shape)
    model.recompute=args.recompute
    seed,_,_,length=model.config
    per_epoch=((len(raw)*9//10-1)//length+args.batch-1)//args.batch
    step=model.opt.step_id if model.opt else 0
    if per_epoch<1 or len(raw)-len(raw)*9//10<=length: cli.error('Insufficient data for context')
    end=step+(args.steps or args.epochs*per_epoch)
    start=time.perf_counter()
    trained=0
    while step<end:
        epoch,skip=divmod(step,per_epoch)
        for i,(x,y) in enumerate(batches(raw,length,args.batch,seed+epoch,True)):
            if i<skip: continue
            loss=model.train_step(x,y)
            if not np.isfinite(loss): raise FloatingPointError('Non-finite loss')
            step+=1
            trained+=y.size
            if step==end or (args.save_every and step%args.save_every==0):
                model.save(args.checkpoint,signature,args.batch)
            if step%200==0 or step==end:
                print(json.dumps(dict(step=step,train_loss=loss,targets=trained)),flush=True)
            if step==end: break
    elapsed=time.perf_counter()-start
    model.opt=None
    total=n=correct=0
    with no_grad():
        for x,y in batches(raw,length,args.batch,seed,False):
            logits=model(x)
            targets=model.xp.asarray(y)
            total+=float(logits.ce(targets).data)*y.size
            correct+=int((logits.data.argmax(-1)==targets).sum())
            n+=y.size
    print(json.dumps(dict(steps=step,dataset=signature,train_seconds_including_save=elapsed,trained=trained,tested=n,accuracy=correct/n,test_loss=total/n,perplexity=np.exp(total/n),sample=model.generate(args.prompt,80))))

if __name__=='__main__': main()
