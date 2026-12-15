"""One independently trained neural spline posterior per Gaussian dataset size."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from sbi.neural_nets import posterior_nn

HERE = Path(__file__).resolve().parent
NS = [5,10,25,50,100,250,500]
LOW, HIGH = [-3.,.1],[4.,4.]
TRAIN, VALID = 16384, 1024
SEED, TEST_SEED = 49201, 49202
BATCH, PATIENCE, EPOCHS, LR = 512, 8, 48, .001
torch.set_num_threads(1)


def stats(x):
    # Sufficient under the Gaussian simulator, including for a non-Gaussian input.
    return np.stack([x.mean(-1),x.std(-1)],axis=-1)


def coordinates(theta,s,n):
    # Invertible output scaling, conditional on the complete sample's statistics.
    return np.stack([np.sqrt(n)*(theta[...,0]-s[...,0])/s[...,1],
                     np.sqrt(2*n)*np.log(theta[...,1]/s[...,1])],axis=-1)


def build(z,s):
    return posterior_nn("nsf",num_transforms=4,num_bins=8,num_blocks=1,
                        hidden_features=48)(z,s)


def train(n):
    rng = np.random.default_rng(SEED+n)
    theta = rng.uniform(LOW,HIGH,size=(TRAIN+VALID,2))
    x = rng.normal(theta[:,:1],theta[:,1:],size=(len(theta),n))
    s = stats(x)
    z = coordinates(theta,s,n)
    np.savez_compressed(HERE/f"bank-{n}.npz",theta=theta,stats=s,n=n,seed=SEED+n,train=TRAIN)
    torch.manual_seed(SEED+n)
    z,s = [torch.tensor(t,dtype=torch.float32) for t in (z,s)]
    model = build(z[:TRAIN],s[:TRAIN])
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=5e-5)
    best,losses = np.inf,[]
    for epoch in range(EPOCHS):
        model.train()
        total = 0.
        for idx in torch.randperm(TRAIN).split(BATCH):
            opt.zero_grad()
            loss = model.loss(z[idx],s[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            total += float(loss.detach())*len(idx)
        schedule.step()
        model.eval()
        with torch.no_grad():
            val = model.loss(z[TRAIN:],s[TRAIN:]).mean().item()
        losses.append([epoch+1,total/TRAIN,val])
        if val < best:
            best,best_epoch,state = val,epoch,deepcopy(model.state_dict())
        if epoch-best_epoch>=PATIENCE:
            break
    np.savetxt(HERE/f"loss-{n}.csv",losses,delimiter=",",header="epoch,train_nll,validation_nll",comments="")
    torch.save(dict(n=n,epoch=best_epoch+1,state=state),HERE/f"fit-{n}.pt")
    print(n,best_epoch+1,best,flush=True)


if __name__=="__main__":
    rng = np.random.default_rng(TEST_SEED)
    component = rng.random(max(NS))<.2
    test = rng.standard_normal(max(NS))+3*component
    np.savez(HERE/"observations.npz",x=test,component=component,seed=TEST_SEED,ns=NS)
    print([stats(test[:n]) for n in NS],flush=True)
    for n in NS:
        if not (HERE/f"fit-{n}.pt").exists():
            train(n)
