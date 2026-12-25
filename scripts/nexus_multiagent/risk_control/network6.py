"""Shared multi-task critic. CPU training, portable state_dict and NumPy inference."""
import numpy as np
import torch
from torch import nn
from lab6 import OUT,TRAIN,VALID,save


def fit():
    torch.manual_seed(73)
    torch.set_num_threads(2)
    data=np.load(OUT/'labels.npz')
    x=torch.from_numpy(data['x'])
    y=torch.from_numpy(data['y'])
    train=torch.from_numpy(np.isin(data['layout'],TRAIN))
    valid=torch.from_numpy(np.isin(data['layout'],VALID))
    assert not (train & valid).any() and (train|valid).all()
    mean=x[train].mean(0)
    std=x[train].std(0).clamp_min(.08)
    z=(x-mean)/std
    net=nn.Sequential(nn.Linear(100,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.008)
    loss1=nn.SmoothL1Loss(beta=.05)
    ce=nn.CrossEntropyLoss()
    bce=nn.BCEWithLogitsLoss()
    def loss(pred,target):
        return 8*loss1(pred[:,0],target[:,0])+ce(pred[:,1:4],target[:,1].long())+.4*bce(pred[:,4],target[:,2])
    best=float('inf')
    hist=[]
    idx=train.nonzero().flatten()
    for epoch in range(100):
        for batch in idx[torch.randperm(len(idx))].split(128):
            optimizer.zero_grad()
            l=loss(net(z[batch]),y[batch])
            l.backward()
            optimizer.step()
        with torch.no_grad():
            v=loss(net(z[valid]),y[valid]).item()
            hist.append(v)
            if v<best:
                best=v
                state={k:t.clone() for k,t in net.state_dict().items()}
                selected=epoch+1
    net.load_state_dict(state)
    torch.save(dict(weights=state,mean=mean,std=std,epoch=selected),OUT/'critic.pt')
    np.savez(OUT/'critic.npz',mean=mean.numpy(),std=std.numpy(),**{k:t.numpy() for k,t in state.items()})
    a=net(z).detach()
    from choose6 import predict
    assert np.allclose(a.numpy(),predict(data['x']),atol=1e-5)
    stats=dict(parameters=sum(p.numel() for p in net.parameters()),epoch=selected,
               train=int(train.sum()),valid=int(valid.sum()),loss=hist)
    for name,sel in [('validation',valid),('unmixed',valid & torch.from_numpy(data['mix']==1.))]:
        stats[name]=dict(n=int(sel.sum()),mae=float(abs(a[sel,0]-y[sel,0]).mean()),
                         mode_acc=float((a[sel,1:4].argmax(1)==y[sel,1]).float().mean()),
                         low_gap_acc=float(((a[sel,4]>0)==y[sel,2]).float().mean()))
    save('training',stats)
    print({k:v for k,v in stats.items() if k!='loss'})


if __name__=='__main__':
    fit()
