"""Cross-fitted linear probes and matched interventions on frozen context encodings."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from experiment import CASES,source,outcomes,design,save,KY,BLOCK
from learner import SEEDS,build,load_model,scaled

CASES10=CASES[1:]
LABELS=('mass','stiffness','tau','frequency','mobile','engagement')


def frequency(mode,m,k,tau):
    # Jacobian in (x,v,r[,y,w]) order. The extra spring is inactive at rest.
    linked=mode!='plain'
    ky=KY[mode]
    size=5 if ky else 3
    a=np.zeros(k.shape+(size,size))
    a[...,0,1]=1.
    a[...,1,0]=-(k+80+95*linked)/m
    a[...,1,1]=-(3+linked)/m
    a[...,1,2]=80/m
    a[...,2,0]=1/tau
    a[...,2,2]=-1/tau
    if ky:
        a[...,1,3]=95/m
        a[...,1,4]=1/m
        a[...,3,4]=1
        a[...,4,:]=np.array([95,1,0,-95-ky,-2.2])/.45
    imag=np.linalg.eigvals(a).imag
    hz=np.where(imag>1e-8,imag,np.inf).min(-1)/(2*np.pi)
    assert np.isfinite(hz).all()
    return hz


def labels(mode,b):
    mass,k,tau,_=design()
    m=np.broadcast_to(mass[:,None],k.shape)
    engaged=(outcomes(mode,b)[:,:,2].max(-1)>10)&bool(b)
    return np.stack((m,k,tau,frequency(mode,m,k,tau),np.full_like(m,bool(KY[mode])),engaged),-1)


def probes(features,truth,name,seed):
    # condition, family, surface, feature. Shuffle complete pairs within fit blocks.
    for block in (0,1):
        order=np.arange(2*BLOCK).reshape(2,BLOCK)
        fit,test=order[1-block],order[block]
        x,z=[features[:,ids].reshape(-1,features.shape[-1]) for ids in (fit,test)]
        y,t=[truth[:,ids].reshape(-1,len(LABELS)) for ids in (fit,test)]
        center=x.mean(0)
        scale=x.std(0)
        scale[scale<1e-10]=1.
        x,z=(x-center)/scale,(z-center)/scale
        mapping=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T)
        for null in (0,1):
            q=y
            if null:
                rng=np.random.default_rng(180820+block)
                q=rng.permutation(y.reshape(-1,2,len(LABELS)),axis=0).reshape(y.shape)
            pred=z@(mapping@(q-q.mean(0)))+q.mean(0)
            for i,label in enumerate(LABELS):
                u,v=t[:,i],pred[:,i]
                row=dict(encoder=name,seed=seed,block=block+1,null=null,target=label)
                if i<4:
                    yield dict(**row,r2=1-((u-v)**2).mean()/u.var(),mae=abs(u-v).mean(),balanced='')
                else:
                    yield dict(**row,r2='',mae='',balanced=.5*((v[u==0]<.5).mean()+(v[u==1]>=.5).mean()))


def swap(model,reader,enc,truth,name,seed):
    def predict(z):
        f=z.flatten(-2)
        context=torch.cat((f[:,:1].expand(-1,2,-1),f[:,1:]),-1)
        inp=torch.cat((context[:,:,None].expand(-1,-1,3,-1),
                       model.speeds.view(1,1,3,1).expand(len(z),2,-1,-1)),-1)
        x=reader(model.predictor(inp).numpy().astype(float))
        return x[:,0,:,9]-x[:,1,:,9]
    swaps=[(('locked',b),('mobile',b)) for b in (0,1)]+[((m,0),(m,1)) for m in KY]
    for key,donor in swaps:
        a,c=[CASES10.index(x) for x in (key,donor)]
        x,y=enc[a],enc[c]
        base=predict(x)
        ref=reader(model(scaled(source(*donor)))[0].numpy().astype(float))
        target=truth[c]-truth[a]
        for intervention,roles,speeds in [('self',slice(0,0),slice(None)),('body',0,slice(None)),
                ('plates',slice(1,3),slice(None)),('weak',slice(None),0),('strong',slice(None),1),
                ('all',slice(None),slice(None))]:
            h=x.clone()
            h[:,roles,speeds]=y[:,roles,speeds]
            p=predict(h)
            if intervention=='all':
                np.testing.assert_allclose(p,ref[:,0,:,9]-ref[:,1,:,9],atol=1e-5,rtol=0.)
            if intervention=='self':
                np.testing.assert_array_equal(p,base)
            for i,ids in enumerate(np.split(np.arange(len(x)),2)):
                yield dict(encoder=name,seed=seed,block=i+1,source=key[0]+str(key[1]),
                           donor=donor[0]+str(donor[1]),swap=intervention,
                           mse_mm2=np.mean((p[ids]-base[ids]-target[ids])**2))


@torch.no_grad()
def run(folder,out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    signals=np.stack([source(*key) for key in CASES10])
    truth=np.stack([labels(*key) for key in CASES10])
    d=np.stack([outcomes(*key)[:,0,:,9]-outcomes(*key)[:,1,:,9] for key in CASES10])
    def flatten(z):
        z=z.reshape(*z.shape[:3],-1)
        return np.concatenate([np.repeat(z[:,:,:1],2,axis=2),z[:,:,1:]],axis=-1)
    table=list(probes(flatten(signals),truth,'raw',''))
    changes=[]
    for seed in SEEDS:
        for name in ('random','fixed','interventions'):
            if name=='random':
                model=build('interventions',seed).eval()
            else:
                model,reader=load_model(folder,name,seed)
            enc=model.encoder(scaled(signals))
            table.extend(probes(flatten(enc.numpy().astype(float)),truth,name,seed))
            if name!='random':
                changes.extend(swap(model,reader,enc,d,name,seed))
    save(out/'probes.csv',table)
    save(out/'swaps.csv',changes)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    opt=cli.parse_args()
    run(opt.folder,opt.out)
