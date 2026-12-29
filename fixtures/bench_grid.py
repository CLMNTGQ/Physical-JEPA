"""Optional engineering cross-check against the separate MuJoCo guide exports."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from robustness import GRID,integrate
from forecast import write


def check(bench):
    grid=bench.parent/'coupling'
    contract=json.loads((grid/'manifest.json').read_text())
    if contract['schema']!='demiurge/oscillator-1/coupling' or contract['passed']!=315:
        raise ValueError('Unverified guide grid')
    def read(base,name,expected):
        file=base/name
        if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError('Mismatched guide export')
        with file.open() as f:
            return list(csv.DictReader(f))
    panels=read(bench,'cases.csv',contract['inputs']['results/cases.csv'])
    samples=read(grid,'samples.csv',contract['outputs']['samples.csv'])
    cases=[row for row in panels if row['level']=='3']
    assert len(samples)==len(GRID)*len(cases)*25 and len(cases)==35
    params=[np.array([float(c[k]) for c in cases]) for k in ('mass_kg','k_N_m','tau_s','speed_m_s')]
    for q in GRID:
        rows=[r for r in samples if (float(r['secondary_kg']),float(r['link_N_m']))==q]
        assert len(rows)==len(cases)*25
        for i,r in enumerate(rows):
            assert r['id']==cases[i//25]['id'] and int(r['ms'])==(i%25+1)*20
        native=np.array([float(r['h125_mm']) for r in rows]).reshape(-1,25)
        for dt in (.002,.001):
            delta=abs(native-integrate(*params,*q,dt))
            yield dict(secondary_kg=q[0],link_N_m=q[1],step_ms=dt*1000,
                       readings=delta.size,max_mm=delta.max(),max_200_mm=delta[:,9].max(),
                       native_sha256=contract['outputs']['samples.csv'])


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('bench',type=Path)
    args.add_argument('out',type=Path)
    opt=args.parse_args()
    write(opt.out/'bench_grid.csv',list(check(opt.bench)))
