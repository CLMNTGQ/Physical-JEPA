"""Vector artwork for the technical note, generated only from schedules and tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import pandas as pd
import numpy as np
from plant import RESULTS, H, L, M, MID, OUTER

ink, teal, amber, grey = '#153447', '#006F68', '#B84621', '#586E7A'
plt.rcParams.update({'font.size':9, 'text.color':ink, 'axes.labelcolor':ink,
    'xtick.color':ink, 'ytick.color':ink, 'axes.titlecolor':ink, 'axes.titlepad':9,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
    'axes.edgecolor':'#A1B3BA', 'pdf.fonttype':42, 'axes.axisbelow':True})


def save(fig, folder, name):
    fig.savefig(folder/f'{name}.pdf', bbox_inches='tight', pad_inches=.025,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def design(folder):
    fig, axes = plt.subplots(1,2,figsize=(7.6,1.98))
    fig.subplots_adjust(wspace=.16)
    for i, ax, title in zip([0,2], axes, ['Weak   /   broken paths','Strong   /   one complete path']):
        ax.set_title(title, fontsize=11, loc='left', weight='bold')
        ax.axis('off')
        ax.set(xlim=(-.66,3.48),ylim=(-1.42,1.34))
        for r,y in enumerate((1,0,-1)):
            ax.text(-.5,y,'ABC'[r],color=grey,ha='center',va='center',fontsize=8)
            for x, u in enumerate((OUTER[r,0],MID[i,r],OUTER[r,1])):
                col,sty,txt = {L:(grey,':','L'),M:(amber,'--','M'),H:(teal,'-','H')}[u]
                left, right = y if x else 0, y if x<2 else 0
                ax.plot([x,x+1],[left,right],lw=2.3,color=col,ls=sty,zorder=1)
                ax.text(x+.5,(left+right)/2,txt,color=col,va='center',ha='center',
                    weight='bold',bbox=dict(facecolor='white',edgecolor='white',pad=1.3))
            for x, lab in ((1,'T'), (2,'P')):
                ax.scatter(x,y,s=344,marker='o',color='#ECF2F4',edgecolor=ink,zorder=2)
                ax.text(x,y,f'{lab}{r+1}',ha='center',va='center',fontsize=8)
        for x,t in ((0,'P0'),(3,'T0')):
            ax.scatter(x,0,s=520,marker='o',color=ink,zorder=2)
            ax.text(x,0,t,color='white',weight='bold',ha='center',va='center',fontsize=8)
    save(fig,folder,'preload-paths')


def observed(folder, source):
    act = pd.read_csv(source/'actions.csv')
    sc = pd.read_csv(source/'scores.csv')
    fig, (a,b) = plt.subplots(1,2,figsize=(7.55,2.52))
    fig.subplots_adjust(wspace=.34)
    for ax in (a,b):
        ax.grid(axis='y',color='#D7E1E5',lw=.8)
        ax.tick_params(length=0,pad=5,labelsize=8.5)
    a.set_title('A    Identified futures, clean history',loc='left',fontsize=10,weight='bold')
    for key,c,m in [('strong',teal,'o'),('intermediate',amber,'s'),('weak',ink,'^')]:
        v = act[act.layout==key]
        a.plot(v.u_N,100*v.identified/v.n,color=c,marker=m,ms=4,lw=1.8)
        a.text(6.43,100*v.identified.iloc[-1]/v.n.iloc[-1],str(v.identified.iloc[-1]),
               fontsize=8.5,color=c,weight='bold',va='center')
    a.set(ylim=(-5,106),xlim=(.65,7.56),xticks=[1,2,3,4,5,6],
          yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'],
          xlabel='Query force (N)')
    for xy,t,c in [((3.45,88),'Strong',teal),((4.25,56),'Intermediate',amber),
                   ((1.1,43),'Weak',ink)]:
        a.text(*xy,t,fontsize=8.4,color=c,weight='bold')
    b.set_title('B    Forecast MSE, noisy history (mm²)',loc='left',fontsize=10,weight='bold')
    b.set_yscale('log')
    for name,c,shape,dy,label in [('adaptive',ink,'^',1.22,'JEPA'),('pooled_raw',amber,'s',1.,'Pooled'),
                                   ('posterior',teal,'o',1.,'Physical')]:
        v = sc[sc.model==name].set_index('layout').loc[['weak','intermediate','strong']]
        b.plot([0,1,2],v.raw,color=c,lw=1.8,marker=shape,ms=4.5)
        b.text(2.12,v.raw.iloc[-1]*dy,label,fontsize=8.5,color=c,weight='bold',va='center')
    b.set(ylim=(.028,3.6),xlim=(-.12,3.15),xticks=[0,1,2],xticklabels=['Weak','Interm.','Strong'],
          xlabel='Placement of past commands')
    b.yaxis.set_major_locator(FixedLocator([.04,.1,.3,1,3]))
    b.yaxis.set_minor_locator(NullLocator())
    b.set_yticklabels(['.04','.1','.3','1','3'])
    save(fig,folder,'preload-outcomes')


def onset(folder, source):
    data = pd.read_csv(source/'grazing.csv')
    fig, a = plt.subplots(figsize=(3.35,1.8))
    a.set_xscale('log',base=2)
    a.xaxis.set_major_locator(FixedLocator([.00002,.0002,.002,.02]))
    a.set_xticklabels(['0.02','0.2','2','20'])
    a.invert_xaxis()
    a.set(ylim=(2.,18.),yticks=[4,8,12,16],xlabel='Separation before halving (mN)')
    a.tick_params(length=0,pad=4,labelsize=8.5)
    a.grid(axis='y',color='#D7E1E5',lw=.8)
    for key,c,label,pos in [('regular',teal,'Established contact',5.75),
                            ('grazing',amber,'First contact at last sample',13.5)]:
        v = data[data.case==key].iloc[1:]
        a.plot(v.depth_N*2,v.relative_repeats,color=c,lw=1.8,marker='o',ms=3.1)
        a.text(.004,pos,label,color=c,weight='bold',fontsize=8.2,va='center')
    save(fig,folder,'preload-onset')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--figures',type=Path,required=True)
    p.add_argument('--source',type=Path,default=RESULTS)
    args = p.parse_args()
    args.figures.mkdir(parents=True,exist_ok=True)
    design(args.figures)
    observed(args.figures,args.source)
    onset(args.figures,args.source)
