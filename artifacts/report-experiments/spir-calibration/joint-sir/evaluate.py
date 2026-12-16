"""Evaluate each separately trained conditional density on its observed prefix."""
import numpy as np
import torch
from train import HERE, inputs, build
from bank import OBS

GRID, LEVEL = 400, .9


@torch.no_grad()
def score(theta,obs,n,grid,truth):
    checkpoint = torch.load(HERE/f"net-{n:02}.pt",map_location="cpu",weights_only=True)
    assert checkpoint["n"] == n
    x = obs[:,:n]
    # The state dictionary replaces all initial weights and standardization buffers.
    model = build(theta[:2],x.expand(2,-1,-1))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    flow = model.net
    context = model.embedding_net(x)
    torch.testing.assert_close(context,model.embedding_net(x.flip(1)),atol=1e-5,rtol=1e-5)
    # Cache the set embedding once per grid. Check against the unmodified network.
    at_truth = model.log_prob(torch.tensor(truth,dtype=torch.float32).reshape(1,1,2),condition=x).item()
    direct = model.log_prob(grid[::5000,None,:],condition=x).flatten()
    flow._embedding_net = torch.nn.Identity()
    scores = torch.cat([flow.log_prob(b,context=context.expand(len(b),-1)) for b in grid.split(4096)])
    torch.testing.assert_close(direct,scores[::5000],rtol=1e-4,atol=1e-4)
    return scores.numpy().reshape(GRID,GRID),checkpoint["epoch"],at_truth


def region(logq):
    p = np.exp(logq.astype(float)-logq.max())
    p /= p.sum()
    ranked = np.sort(p.ravel())[::-1]
    cutoff = ranked[np.searchsorted(ranked.cumsum(),LEVEL)]
    mask = p>=cutoff
    assert LEVEL-1e-10 <= p[mask].sum() <= LEVEL + cutoff + 1e-10
    return p,mask


if __name__ == "__main__":
    data = np.load(OBS)
    assert data["taus"][0]==0 and data["visits"].tolist()==[5,10]
    obs = inputs(data["observed"][0:1])
    theta = torch.tensor(np.load(HERE/"sets.npz")["theta"],dtype=torch.float32)
    axis = (np.arange(GRID)+.5)/GRID
    grid = torch.tensor(np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2),dtype=torch.float32)
    truth = data["truth"]
    cell = tuple((truth[::-1]*GRID).astype(int))
    rows, masks, scores = [],[],[]
    for n in range(1,obs.shape[1]+1):
        logq,epoch,at_truth = score(theta,obs,n,grid,truth)
        p,mask = region(logq)
        mean = [p.sum(0)@axis,p.sum(1)@axis]
        coarse = region(logq[::2,::2])[1].mean()
        row = [n,epoch,*mean,mask.mean(),p[mask].sum(),mask.sum(),int(mask[cell]),coarse,int(at_truth>=logq[mask].min()),at_truth,logq[mask].min()]
        print(n,np.round(mean,4),round(mask.mean(),6),bool(mask[cell]),flush=True)
        rows.append(row)
        masks.append(mask)
        scores.append(logq)
    np.savez_compressed(HERE/"regions.npz",axis=axis,ns=np.arange(1,len(rows)+1),
                        mask=masks,logq=scores,means=np.array(rows)[:,2:4],level=LEVEL,
                        truth=truth,seeds=data["seeds"][0],visits=data["visits"])
    np.savetxt(HERE/"area.csv",rows,delimiter=",",fmt="%.10g",comments="",
        header="n,best_epoch,mean_transmission,mean_recovery,area,mass,cells,contains_truth_cell,coarse_area,contains_truth,logq_truth,logq_cutoff")
