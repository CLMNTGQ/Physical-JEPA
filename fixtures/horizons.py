"""Post hoc timing audit using archived predictions, without selecting a new horizon."""
import argparse
from pathlib import Path
import numpy as np
from forecast import write
from models import SEEDS
from panels import PANELS,outcomes
from score import read_predictions,effect


def curves(path):
    predictions=read_predictions(path)
    predictions['direct_both']=np.stack([read_direct(path,s) for s in SEEDS])
    for i,panel in enumerate(PANELS):
        truth=effect(outcomes(panel))
        for name,p in predictions.items():
            error=effect(p[:,384*i:384*i+192])-truth
            rmse=np.sqrt(np.mean(error**2,axis=(0,1,2)))
            spread=np.sqrt(np.mean((error[:,:,2]-error[:,:,0])**2,axis=(0,1)))
            for t in range(25):
                yield dict(panel=panel,model=name,ms=(t+1)*20,signed_mm=rmse[t],action_mm=spread[t])


def read_direct(path,s):
    with np.load(path/f'factorial_{s}.npz',allow_pickle=False) as data:
        return data['direct_both']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('forecasts',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    write(args.out/'horizons.csv',list(curves(args.forecasts)))
