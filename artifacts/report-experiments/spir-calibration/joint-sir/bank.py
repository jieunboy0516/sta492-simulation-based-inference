"""Extend each original training pair to 15 independent outbreaks at its parameter."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1]
sys.path.insert(0, str(REPORT))
from sir.model import simulate
BANK = REPORT/"observation_schedules/visits5_10/training-bank.npz"
OBS = REPORT/"expected_coverage/visits5_10/results/observations.npz"
SEED, MAX_N = 195272, 15

if __name__ == "__main__":
    d = np.load(BANK)
    test = np.load(OBS)
    theta = d["theta"]
    print(d.files,theta.shape,flush=True)
    assert list(d["visits"])==list(test["visits"])==[5,10]
    seeds = np.empty((len(theta),MAX_N),dtype=np.uint64)
    seeds[:,0] = d["seeds"]
    seeds[:,1:] = np.random.default_rng(SEED).integers(2**32,2**62,(len(theta),MAX_N-1))
    assert not np.intersect1d(seeds,test["seeds"]).size
    assert (np.diff(np.sort(seeds,axis=1),axis=1)>0).all()
    maps = np.empty((*seeds.shape,d["maps"].shape[1]),dtype=np.uint8)
    maps[:,0] = d["maps"]
    for j in range(MAX_N):
        for i in range(len(theta) if j else 12):
            path = simulate(theta[i],10,int(seeds[i,j]),24,2)
            packed = np.packbits(path[[5,10]]==1)
            if j==0:
                assert np.array_equal(packed,maps[i,j])
            else:
                maps[i,j] = packed
        print(j+1,flush=True)
    np.savez_compressed(HERE/"sets.npz",theta=theta,maps=maps,seeds=seeds,seed=SEED,
                        visits=d["visits"],map_shape=d["map_shape"],n_train=d["n_train"])
