"""Evaluator side only. Project physical identities from indexed simulator branches."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

import numpy as np

from pilot_contract import Exposure, audit_exposure, source_tensor

BODIES = ('15','120')
SURFACES = ('fast','slow')
BRIDGES = (('0','rigid'),('35','linear900'),('95','linear1500'))
LOADS = {m/1000:str(m) for m in (0,15,35,67.5,95,120)}


def identity(cfg, branch):
    if (cfg['schema'] not in ('demiurge/scenario-1','demiurge/scenario-2')
        or cfg['friction_index']!='dof' or cfg['physics_dt_s'] not in (.0025,.00125)
        or cfg['payload_kg'] not in LOADS or type(cfg['payload_kg']) not in (int,float)
        or type(cfg['seed']) is not int or not 0<=cfg['seed']<2**32):
        raise ValueError('Unknown configuration')
    def item(k):
        i=branch[k]
        if type(i) is not int or not 0<=i<len(cfg[k+'es' if k in ('prefix','suffix') else 'surfaces']):
            raise ValueError('Invalid branch index')
        return cfg[k+'es' if k in ('prefix','suffix') else 'surfaces'][i]
    action=item('suffix')
    if type(action) is not int or action not in range(8) or item('prefix')!=[[action,50]]:
        raise ValueError('Expected a constant command across 50 + 70 ticks')
    w=item('surface')
    if w.get('rigid') is True and len(w)==1:
        floor='rigid'
    elif w.get('rigid') is False and set(w)=={'rigid','linear_stiffness_N_m'}:
        k=w['linear_stiffness_N_m']
        if cfg['schema']!='demiurge/scenario-2' or type(k) is not int or k not in (900,1500):
            raise ValueError('Invalid reference')
        floor=f'linear{k}'
    elif (w.get('rigid') is False and set(w)=={'rigid','tau_s','gap_m'}
          and w['tau_s'] in (.08,.8) and w['gap_m'] in (.0076,.0079,.0082)):
        floor='fast' if w['tau_s']==.08 else 'slow'
        if w['gap_m']!=.0079:
            floor+=str(w['gap_m'])
    else:
        raise ValueError('Unrecognized or prepared surface')
    return LOADS[cfg['payload_kg']],floor,action,cfg['physics_dt_s']


def audit(records, planned_ids):
    if Counter(r['id'] for r in records)!=Counter(planned_ids):
        raise ValueError('Actual access differs from plan')
    parents, seen, exposed = {},defaultdict(list),[]
    for r in records:
        cfg=r['scenario']
        b,s,a,dt=identity(cfg,r['branch'])
        stage='fit' if r['stage']=='target_update' else r['stage']
        if parents.setdefault(cfg['seed'],r['parent'])!=r['parent']:
            raise ValueError('Reset seed reused with different ancestry')
        exposed.append(Exposure(stage,r['family'],r['parent'],b,s))
        if stage=='evaluate' and b in BODIES and s in SURFACES:
            seen[r['family'],r['parent']].append((b,s,a,dt))
    families=audit_exposure(exposed,BODIES,SURFACES)
    required=Counter(product(BODIES,SURFACES,range(8),(.0025,.00125)))
    if any(Counter(v)!=required for v in seen.values()):
        raise ValueError('Incomplete paired launches')
    return families


def packet(records,body,surface,step,expected):
    library={}
    for cfg,branch,ticks,x in records:
        b,s,a,dt=identity(cfg,branch)
        key=b,s,a
        if key not in expected or key in library or dt!=step:
            raise ValueError('Unplanned or duplicate source')
        if sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()!=expected[key]:
            raise ValueError('Altered source')
        library[key]=(ticks,x)
    if len(library)!=18 or set(expected)!=set(library):
        raise ValueError('Expected the complete source packet')
    return source_tensor(library,body,surface,BRIDGES,BODIES,SURFACES)
