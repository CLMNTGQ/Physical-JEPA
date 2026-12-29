"""Descriptive audit of the existing matched draws. No learning or additional draws."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mode_test'))
from experiment import KY, source, outcomes, NOISE, SOURCE


def check(mode):
    # Matched additive noise cancels exactly between paired settings.
    gap=np.abs(source(mode,1)-source(mode,0))
    assert np.array_equal(gap[:,:,0,:],np.zeros_like(gap[:,:,0,:]))
    fast=gap[:,:,1,:].max(axis=-1)
    delta=outcomes(mode,1)[...,9]-outcomes(mode,0)[...,9]
    contrast=delta[:,0]-delta[:,1]
    floor=np.sqrt(np.mean(contrast**2))/2
    strongest=np.sqrt(np.mean(contrast[:,-1]**2))/2
    return len(fast),int((fast>0).all(axis=1).sum()),fast.min(),floor,strongest


if __name__=='__main__':
    print('Reference speeds',SOURCE,'noise SD in mm',NOISE)
    print('mode, families, separated on all three fast references, min peak gap, pooled floor, fast query floor')
    for key in KY:
        print(key,*check(key),sep=', ')
