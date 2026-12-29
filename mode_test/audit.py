"""Recount frozen forecasts and explore sensitivity to switching the extra spring."""
import csv
from pathlib import Path
import sys
import numpy as np
from experiment import CASES, BLOCK, KY, outcomes, integrate, save


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def native(folder):
    cases=read(folder/'cases.csv')
    frames=read(folder/'samples.csv')
    obs={(int(r['id']),int(r['ms'])):float(r['h125_mm']) for r in frames}
    assert len(cases)==280 and len(obs)==7000
    worst=0.
    for name in ('locked','low','mobile','high'):
        for b in (0,1):
            group=[r for r in cases if int(r['ky_N_m'])==KY[name] and int(r['threshold'])==b]
            assert len(group)==35
            x=[np.array([float(r[k]) for r in group]) for k in ('mass_kg','k_N_m','tau_s','speed_m_s')]
            y=integrate(*x,name,b)
            expected=[[obs[int(r['id']),ms] for ms in range(20,501,20)] for r in group]
            worst=max(worst,abs(y-expected).max())
    print('Maximum 2 ms study to 0.125 ms native difference in mm',worst)
    assert worst<.01


def recount(folder,out):
    pooled={(r['mode'],int(r['threshold']),r['model']):float(r['rmse_mm'])
            for r in read(Path(__file__).parent/'results/summary.csv')}
    truth=np.stack([np.diff(outcomes(*key)[...,9],axis=1)[:,0] for key in CASES])
    table=[]
    with np.load(folder/'predictions.npz',allow_pickle=False) as archive:
        for name in ['zero',*archive.files]:
            errors=-truth[None]
            if name!='zero':
                y=archive[name][:,:,:2*BLOCK,:,:,9]
                errors=errors+np.diff(y,axis=3)[:,:,:,0]
            rmse=np.sqrt(np.mean(errors**2,axis=(0,2,3)))
            np.testing.assert_allclose(rmse,[pooled[m,b,name] for m,b in CASES],rtol=1e-9)
            for mode in KY:
                off,on=[CASES.index((mode,b)) for b in (0,1)]
                diff=errors[:,on]-errors[:,off]
                v=(diff**2).mean(axis=(0,2))
                table.append(dict(mode=mode,model=name,rmse_mm=np.sqrt(v.mean()),
                                  first_mm=np.sqrt(v[:BLOCK].mean()),second_mm=np.sqrt(v[BLOCK:].mean())))
    save(out,table)


if __name__=='__main__':
    recount(Path(sys.argv[1]),Path(sys.argv[2]))
    if len(sys.argv)>3:
        native(Path(sys.argv[3]))
