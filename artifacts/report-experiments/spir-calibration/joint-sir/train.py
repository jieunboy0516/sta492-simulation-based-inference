"""Train one conditional spline flow from scratch on each prefix length."""
from pathlib import Path
from copy import deepcopy
import time
import numpy as np
import torch
from torch import nn
from sbi.neural_nets import posterior_nn

HERE = Path(__file__).resolve().parent
SEED, BATCH, EPOCHS, PATIENCE = 8510, 512, 80, 12
LR = .001
torch.set_num_threads(1)


def inputs(maps):
    """Keep every cell and append local spatial statistics of each outbreak."""
    x = maps.astype(np.float32)
    counts = x.sum((-1,-2))
    edge = ((x[...,1:,:]*x[...,:-1,:]).sum((-1,-2)) +
            (x[...,:,1:]*x[...,:,:-1]).sum((-1,-2)))
    r = np.arange(24,dtype=np.float32)-11.5
    radius = (x*np.hypot(r[:,None],r)).sum((-1,-2))/counts.clip(1)
    overlap = (x[...,0,:,:]*x[...,1,:,:]).sum((-1,-2))[...,None]
    stats = np.concatenate([np.sqrt(counts),radius,edge/counts.clip(1),
                            overlap/counts[...,:1].clip(1)],-1)
    return torch.from_numpy(np.concatenate([x.reshape(*counts.shape[:-1],1152),stats],-1))


class SetEncoder(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.register_buffer("center",stats.mean((0,1)))
        self.register_buffer("scale",stats.std((0,1)))
        self.cells = nn.Sequential(nn.Linear(1152,16),nn.SiLU())
        self.features = nn.Sequential(nn.Linear(23,32),nn.SiLU(),nn.Linear(32,16))

    def forward(self,x):
        spatial = (x[...,1152:] - self.center)/self.scale
        raw = self.cells(x[...,:1152])
        learned = self.features(torch.cat([raw,spatial],-1))
        return torch.cat([spatial,learned],-1).mean(1)


def build(theta,x):
    encoder = SetEncoder(x[...,1152:])
    return posterior_nn("nsf",embedding_net=encoder,z_score_x=None,
                        num_transforms=4,num_bins=8,num_blocks=1,hidden_features=48)(theta,x)


def fit(n,theta,x,split):
    start = time.monotonic()
    torch.manual_seed(SEED+n)
    net = build(theta[:split],x[:split])
    opt = torch.optim.Adam(net.parameters(),lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    losses, best = [], float("inf")
    for epoch in range(EPOCHS):
        net.train()
        total = 0.
        for idx in torch.randperm(split).split(BATCH):
            opt.zero_grad()
            loss = net.loss(theta[idx],x[idx]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            total += loss.item()*len(idx)
        schedule.step()
        net.eval()
        with torch.no_grad():
            val = net.loss(theta[split:],x[split:]).mean().item()
        losses.append([epoch+1,total/split,val])
        if val < best:
            best, best_epoch = val, epoch
            state = deepcopy(net.state_dict())
        if epoch-best_epoch >= PATIENCE:
            break
    np.savetxt(HERE/f"loss-{n:02}.csv",losses,delimiter=",",header="epoch,train_nll,validation_nll",comments="")
    torch.save(dict(weights=state,n=n,seed=SEED+n,epoch=best_epoch+1),HERE/f"net-{n:02}.pt")
    print(n,best_epoch+1,round(best,3),round(time.monotonic()-start,1),"s",flush=True)


if __name__=="__main__":
    data = np.load(HERE/"sets.npz")
    theta = torch.tensor(data["theta"],dtype=torch.float32)
    packed = data["maps"]
    x = torch.cat([inputs(np.unpackbits(batch,axis=-1).reshape(*batch.shape[:2],2,24,24))
                   for batch in np.array_split(packed,32)])
    for n in range(1,x.shape[1]+1):
        if not (HERE/f"net-{n:02}.pt").exists():
            fit(n,theta,x[:,:n],int(data["n_train"]))
