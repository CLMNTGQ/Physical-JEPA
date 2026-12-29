"""Integration budget and optional offline agreement with independently generated fixtures."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from dynamics import simulate
from panels import PANELS,outcomes


def check(bench):
    expected={'samples':'d95d00a61db4c621ce5511cefad54e1a69530a4544070400d6bf16915f5d92c0',
              'cases':'814676ea5c5fc3e8f9a264a43530849787554cb301ddc1852a9c2f8447f6536b'}
    def read(name):
        p=bench/(name+'.csv')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected[name]:
            raise ValueError(f'Unexpected file {p}')
        with p.open() as f:
            return list(csv.DictReader(f))

    cases,samples=read('cases'),read('samples')
    keys=['mass_kg','k_N_m','tau_s','speed_m_s','level']
    pars=[np.array([float(r[k]) for r in cases]) for k in keys]
    native=np.array([float(r['h125_mm']) for r in samples]).reshape(-1,25)
    for i,r in enumerate(samples):
        assert r['id']==cases[i//25]['id'] and int(r['ms'])==20*(1+i%25)
    assert all(int(r['passed']) for r in cases)
    return [('mujoco',step*1000,len(cases),np.max(abs(simulate(*pars,dt=step)-native)),
             np.max(abs(simulate(*pars,dt=step)[:,9]-native[:,9]))) for step in (.002,.001)]


def main(out,bench=None):
    rows=[]
    for panel in PANELS:
        d=outcomes(panel)-outcomes(panel,.001)
        peak=np.max(abs(d[:,0,:,9]-d[:,1,:,9]))
        rows.append((panel,2.,len(d),np.max(abs(d)),peak))
        if peak>=.01:
            raise RuntimeError(f'{panel} unresolved numerical error {peak}')
    if bench:
        rows.extend(check(bench))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'numerics.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['panel','step_ms','count','max_path_mm','max_signed_or_single_200_mm'])
        writer.writerows(rows)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    args.add_argument('--bench',type=Path)
    options=args.parse_args()
    main(options.out,options.bench)
