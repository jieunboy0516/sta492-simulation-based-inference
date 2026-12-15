"""Evaluate NPE, exact Gaussian-model posterior and forward KL on one grid."""
import csv
import numpy as np
from scipy.integrate import quad
import torch
from train import HERE, NS, LOW, HIGH, build, stats, coordinates

STEP, LEVEL = .005, .9
TARGET = np.array([.6,np.sqrt(2.44)])


def entropy():
    def integrand(x):
        p = (.8*np.exp(-x*x/2)+.2*np.exp(-(x-3)**2/2))/np.sqrt(2*np.pi)
        return -p*np.log(p) if p>0 else 0.
    return quad(integrand,-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)[0]


def kl(mu,sigma):
    return (.5*np.log(2*np.pi)+np.log(sigma)
            +(TARGET[1]**2+(mu-TARGET[0])**2)/(2*sigma**2)-entropy())


@torch.no_grad()
def npe(n,s,grid):
    checkpoint = torch.load(HERE/f"fit-{n}.pt",weights_only=True,map_location="cpu")
    assert checkpoint["n"]==n
    dummy = torch.tensor([[0.,0.],[1.,1.]])
    model = build(dummy,dummy)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    z = torch.tensor(coordinates(grid,s,n).reshape(-1,2),dtype=torch.float32)
    context = torch.tensor(s[None],dtype=torch.float32)
    logq = torch.cat([model.log_prob(b[:,None],condition=context).flatten()
                      for b in z.split(4096)]).numpy().reshape(grid.shape[:2])
    # |dz/dtheta| = sqrt(2)*n/(s_x*sigma), where s_x is fixed for each dataset.
    return logq+np.log(np.sqrt(2)*n/(s[1]*grid[...,1]))


def region(logp,mu,sigma,target=TARGET):
    mass = np.exp(logp-logp.max())
    mass /= mass.sum()
    ordered = np.sort(mass.ravel())[::-1]
    cut = ordered[np.searchsorted(ordered.cumsum(),LEVEL)]
    mask = mass>=cut
    content = mass[mask].sum()
    assert LEVEL-1e-10 <= content <= LEVEL+cut+1e-10
    mean = np.array([mass.sum(0)@mu,mass.sum(1)@sigma])
    return mask,mean,[*mean,np.linalg.norm(mean-target),mask.sum()*STEP**2,content,mask.sum()]


def evaluate(folder=HERE,target=TARGET,divergence=kl):
    obs = np.load(folder/"observations.npz")
    assert np.array_equal(obs["ns"],NS)
    mu,sigma = [np.arange(lo+STEP/2,hi,STEP) for lo,hi in zip(LOW,HIGH)]
    m,t = np.meshgrid(mu,sigma)
    grid = np.stack([m,t],axis=-1)
    landscape = divergence(m,t)
    assert np.linalg.norm(grid.reshape(-1,2)[landscape.argmin()]-target)<STEP
    print("minimum KL",divergence(*target),flush=True)
    scores, masks, means, exact_masks, rows = [],[],[],[],[]
    for n in NS:
        s = stats(obs["x"][:n])
        logq = npe(n,s,grid)
        logp = -n*(np.log(t)+(s[1]**2+(m-s[0])**2)/(2*t**2))
        mask,mean,summary = region(logq,mu,sigma,target)
        ref,refmean,reference = region(logp,mu,sigma,target)
        scores.append((logq-logq.max()).astype(np.float32))
        masks.append(mask)
        exact_masks.append(ref)
        means.append(mean)
        coarse = region(logq[::2,::2],mu[::2],sigma[::2],target)[0].sum()*(STEP*2)**2
        rows.append([n,*s,*summary,*reference,np.linalg.norm(mean-refmean),coarse])
        y,x = np.where(mask)
        print(n,mean,summary[3],refmean,reference[3],mu[x.min()],mu[x.max()],sigma[y.min()],sigma[y.max()],flush=True)
    with (folder/"results.csv").open("w",newline="") as f:
        w = csv.writer(f)
        labels = ["mean_mu","mean_sigma","distance_to_projection","area","mass","cells"]
        w.writerow(["n","sample_mean","sample_sd"]+[k+l for k in ("npe_","exact_") for l in labels]
                   +["distance_between_means","npe_coarse_area"])
        w.writerows(rows)
    np.savez_compressed(folder/"regions.npz",ns=NS,mu=mu,sigma=sigma,kl=landscape,
        target=target,kl_min=divergence(*target),means=means,logq=scores,mask=masks,exact_mask=exact_masks,level=LEVEL,step=STEP)


if __name__=="__main__":
    evaluate()
