"""Score the 20 NPEs and their equal-weight density mixture on the report outbreaks."""
import numpy as np
import torch
from scipy.special import logsumexp
from fit import HERE, DATA, SEEDS, weights
from expected_coverage import epc

OLD = HERE.parent/"ensemble"/"coverage.npz"
N, PROPOSALS, SEED = 2000, 3000, 41
K = len(SEEDS)
GAMMA = epc.GAMMAS


def load(seed,shape):
    epc.WEIGHTS = str(weights(seed))
    return epc.load("npe",shape)[0].posterior_estimator


@torch.no_grad()
def score(models,x,reference):
    # The random stream for the first five matches the smaller ensemble.
    samples,accepted = [],[]
    for model in models:
        proposal = model.sample((PROPOSALS,),condition=x)[:,0]
        valid = proposal[((proposal>=0)&(proposal<=1)).all(1)]
        accepted.append(len(valid))
        while len(valid)<N:
            extra = model.sample((PROPOSALS,),condition=x)[:,0]
            valid = torch.cat([valid,extra[((extra>=0)&(extra<=1)).all(1)]])
        samples.append(valid[:N])
    mixture = torch.cat([s[:N//K] for s in samples])
    assert mixture.shape == reference.shape == (N,2) and min(accepted)>0
    own,shared,ref = [],[],[]
    for model,s,count in zip(models,samples,accepted):
        points = torch.cat([s,mixture,reference])
        lp = torch.cat([model.log_prob(b[:,None,:],condition=x).flatten()
                        for b in points.split(1000)]).double().numpy()
        a,b,c = np.split(lp-np.log(count/PROPOSALS),3)
        own.append(a)
        shared.append(b)
        ref.append(c)
    # Only combine densities after accounting for each member's prior leakage.
    values = np.vstack([own,logsumexp(shared,axis=0)-np.log(K)])
    log_ref = np.vstack([ref,logsumexp(ref,axis=0)-np.log(K)])
    assert values.shape == log_ref.shape == (K+1,N)
    thresholds = np.quantile(values,1-GAMMA,axis=1).T
    inside = (log_ref[:,:,None]>=thresholds[:,None,:]).sum(1)
    return inside,thresholds,log_ref,accepted


if __name__=="__main__":
    torch.set_num_threads(1)
    obs = np.load(DATA/"observations.npz")
    posterior = np.load(DATA/"reference.npz")
    old = np.load(OLD)
    feasible = posterior["feasible"]
    assert np.array_equal(feasible,old["feasible"]) and np.array_equal(GAMMA,old["gammas"])
    assert np.array_equal(old["seeds"],SEEDS[:5]) and np.array_equal(obs["taus"],old["taus"])
    x = obs["observed"]
    draws = posterior["theta"][:,:,:,::epc.REFERENCE_THIN].reshape(*feasible.shape,-1,2)
    models = [load(seed,x.shape[2:]) for seed in SEEDS]
    rows = []
    for i,tau in enumerate(obs["taus"]):
        for j in np.flatnonzero(feasible[i]):
            torch.manual_seed(SEED+i*x.shape[1]+int(j))
            rows.append(score(models,torch.tensor(x[i,j].reshape(1,-1),dtype=torch.float32),
                              torch.tensor(draws[i,j],dtype=torch.float32)))
        print("Finished",tau,len(rows),flush=True)
    inside,thresholds,log_ref,accepted = map(np.stack,zip(*rows))
    assert np.isfinite(log_ref).all() and (np.diff(inside,axis=-1)>=0).all()
    assert inside.shape==(feasible.sum(),K+1,len(GAMMA))
    print("Max count change for original members",abs(inside[:,:5]-old["inside"][:,:5]).max())
    np.savez_compressed(HERE/"coverage.npz",inside=inside,thresholds=thresholds,log_ref=log_ref,
                        accepted=accepted,proposals=PROPOSALS,feasible=feasible,taus=obs["taus"],
                        gammas=GAMMA,seeds=SEEDS,seed=SEED,q_draws=N,reference_draws=N,
                        reference_thin=epc.REFERENCE_THIN)
