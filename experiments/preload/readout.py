"""Post-pilot check of the fixed decoder. No optimization or changing scores."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from plant import Families, MM, ARMS, RESULTS, SEEDS, embed, decode
from inverse import posterior
from learn import particles
from assess import write


def report(cache):
    f = Families()
    mse = lambda a, b: np.mean(np.square((a-b)*MM))
    y = f.targets()
    oracle = mse(decode(embed(y)), y)
    rows = []
    for arm in ARMS:
        s = f.history(arm)
        grid, p = posterior(s, 96)
        mu = (p@grid.reshape(len(grid),-1)).reshape(y.shape)
        via = decode(embed(mu))
        for mode in ('adaptive', 'trace', 'pooled_raw'):
            distances, latent, errors, crossed = [], [], [], []
            for seed in SEEDS:
                raw, z = particles(cache,mode,seed,s)
                yhat, zhat = raw.mean(1), z.mean(1)
                distances.append(mse(yhat,mu))
                latent.append(np.mean((zhat-embed(mu))**2))
                errors.append(mse(yhat,y))
                crossed.append(2*MM**2*np.mean((yhat-mu)*(mu-y)))
            assert np.isclose(np.mean(errors), mse(mu,y)+np.mean(distances)+np.mean(crossed))
            rows.append(dict(layout=arm, model=mode, truth_roundtrip=oracle,
                physical=mse(mu,y), physical_roundtrip=mse(via,y),
                physical_distortion=mse(mu,via), to_physical=np.mean(distances),
                to_physical_latent=np.mean(latent), cross_term=np.mean(crossed),
                empirical=np.mean(errors)))
    return rows


if __name__ == '__main__':
    a = ArgumentParser()
    a.add_argument('--cache',type=Path,required=True)
    a.add_argument('--out',type=Path,default=RESULTS)
    cfg = a.parse_args()
    torch.set_num_threads(1)
    write(cfg.out,dict(readout=report(cfg.cache)))
