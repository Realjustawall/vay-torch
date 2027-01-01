"""Optional PyTorch interoperability. Not the independent Tensor backend."""
import torch
from torch import nn
from torch.utils.data import DataLoader

def loader(dataset,batch_size=16,workers=0,seed=711,training=True):
    distributed=torch.distributed.is_initialized()
    sampler=torch.utils.data.DistributedSampler(dataset,shuffle=training,seed=seed) if distributed else None
    return DataLoader(dataset,batch_size,shuffle=training and sampler is None,
                      generator=torch.Generator().manual_seed(seed),sampler=sampler,
                      num_workers=workers,persistent_workers=workers>0,
                      prefetch_factor=2 if workers else None)

def prepare(module,device,compile_graph=False):
    module=module.to(device)
    if compile_graph:
        module=torch.compile(module)
    if torch.distributed.is_initialized():
        ids=[torch.device(device).index] if torch.device(device).type=='cuda' else None
        module=nn.parallel.DistributedDataParallel(module,device_ids=ids)
    return module

def classifier(classes,video=False):
    conv,pool,avg=(nn.Conv3d,nn.MaxPool3d,nn.AdaptiveAvgPool3d) if video else (nn.Conv2d,nn.MaxPool2d,nn.AdaptiveAvgPool2d)
    return nn.Sequential(conv(3,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),pool(2),
                         conv(32,64,3,padding=1),nn.SiLU(),avg(1),nn.Flatten(),
                         nn.Dropout(.1),nn.Linear(64,classes))

class MediaVAE(nn.Module):
    """RGB images [N,3,32,32] or clips [N,3,8,32,32], values in [0,1]."""
    def __init__(self,video=False,latent=64):
        super().__init__()
        conv,up=(nn.Conv3d,nn.ConvTranspose3d) if video else (nn.Conv2d,nn.ConvTranspose2d)
        shape=(64,2,8,8) if video else (64,8,8)
        size=2*4096 if video else 4096
        self.latent=latent
        self.encoder=nn.Sequential(conv(3,32,4,2,1),nn.SiLU(),conv(32,64,4,2,1),
                                   nn.SiLU(),nn.Flatten(),nn.Linear(size,latent*2))
        self.decoder=nn.Sequential(nn.Linear(latent,size),nn.Unflatten(1,shape),
                                   up(64,32,4,2,1),nn.SiLU(),up(32,3,4,2,1),nn.Sigmoid())

    def forward(self,x):
        mu,logvar=self.encoder(x).chunk(2,dim=1)
        z=mu+torch.randn_like(mu)*(logvar*.5).exp()
        recon=self.decoder(z)
        kl=(mu.square()+logvar.exp()-1-logvar).sum(1).mean()*.5
        return recon, (recon-x).square().flatten(1).sum(1).mean()+kl

    @torch.no_grad()
    def sample(self,count):
        w=next(self.parameters())
        return self.decoder(torch.randn(count,self.latent,device=w.device,dtype=w.dtype))

def update(model,batch,optimizer,criterion=None,amp_dtype=None,scaler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device=next(model.parameters()).device
    with torch.autocast(device.type,dtype=amp_dtype,enabled=amp_dtype is not None):
        if criterion is None:
            _,loss=model(batch.to(device))
        else:
            x,y=batch
            loss=criterion(model(x.to(device)),y.to(device))
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    return loss.detach()
