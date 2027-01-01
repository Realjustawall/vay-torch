"""Shape and update checks only. No pretrained weights."""
from torch_backend import classifier, MediaVAE, update, torch, nn

def test_media():
    torch.manual_seed(711)
    torch.set_num_threads(2)
    for video in [False,True]:
        x=torch.rand((2,3,8,32,32) if video else (2,3,32,32))
        for model in [classifier(3,video),MediaVAE(video)]:
            opt=torch.optim.AdamW(model.parameters())
            old=next(model.parameters()).detach().clone()
            if isinstance(model,MediaVAE):
                loss=update(model,x,opt)
                assert model.sample(2).shape==x.shape
            else:
                loss=update(model,(x,torch.tensor([0,2])),opt,nn.CrossEntropyLoss())
            assert torch.isfinite(loss) and not torch.equal(old,next(model.parameters()))
            print(video,model.__class__.__name__,loss.item())

if __name__=='__main__': test_media()
