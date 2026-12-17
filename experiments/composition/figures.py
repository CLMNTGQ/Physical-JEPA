"""Build the active manuscript's vector figures from the archived histories and scores."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from relocation import experiment

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results/composition'
INK, GREEN, RUST, BLUE = '#153447', '#006F68', '#B3431A', '#6285A1'
plt.rcParams.update({'font.size': 8.5, 'text.color': INK, 'axes.labelcolor':INK,
                     'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype':42,
                     'font.family':'DejaVu Sans', 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.bottom':False, 'axes.spines.left':False,
                     'xtick.major.size':0,'ytick.major.size':0})


def finish(f, name):
    f.savefig(out/(name+'.pdf'), bbox_inches='tight', pad_inches=.025,
              metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)


def chain():
    fig, ax = plt.subplots(figsize=(7.1,1.56))
    ax.set(xlim=(-.48,7.48),ylim=(-.72,.88))
    ax.axis('off')
    ax.plot([0,0,7,7],[.19,.67,.67,.19],ls='--',color=BLUE,lw=1.2,zorder=1)
    ax.text(3.5,.67,'  Predict this unobserved pairing  ',ha='center',va='center',
            color=INK,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
    for i, label in enumerate(['B0','E1','B1','E2','B2','E3','B3','E0']):
        if i<7:
            ax.plot([i,i+1],[0,0],lw=3.0 if i==3 else 1.5,zorder=1,
                    color=RUST if i==3 else '#96ABB6')
            ax.text(i+.50,-.22,str(i+1),ha='center',fontsize=8,
                    weight='bold' if i==3 else 'normal',color=RUST if i==3 else INK)
        col = GREEN if i%2==0 else INK
        ax.scatter([i],[0],s=440,marker='o' if i%2==0 else 's',facecolor=col,zorder=2)
        ax.text(i,0,label,ha='center',va='center',color='white',weight='bold',fontsize=8)
    ax.text(0,-.55,'Body',ha='center',color=GREEN,weight='bold')
    ax.text(7,-.55,'Environment',ha='center',color=INK,weight='bold')
    ax.text(3.5,-.55,'Only history 4 changes',ha='center',color=RUST,weight='bold')
    finish(fig,'memory-chain')


def paired():
    d = pd.read_csv(RESULTS/'test_scores.csv')
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.1),gridspec_kw={'wspace':.31})
    for ax, domain, name, control in zip(axes,('platform','spring'),
            ('Platform','Spring'),('trace','learned')):
        v = d[(d.domain==domain) & (d.edges==7)].pivot(index='seed',columns='method',values='mse')
        assert len(v)==12
        diff = 1000*(v[control]-v.matrix)
        y = np.arange(12)
        ax.axvline(0,color=INK,lw=.8)
        ax.barh(y,diff,color=np.where(diff>0,GREEN,RUST),height=.66)
        ax.invert_yaxis()
        ax.set_yticks(y,[str(a) for a in v.index],fontsize=6.6)
        ax.set_title(f'{name}   /   '+('trace control' if domain=='platform' else 'learned recursion'),
                     loc='left',weight='bold',fontsize=9)
        ax.set_xlabel('Control error − matrix error  (× 1,000)',fontsize=7.8)
        ax.grid(axis='x',lw=.45,color='#BBD1D4',alpha=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Initialization index')
    finish(fig,'memory-pairs')


def resolution():
    df = pd.read_csv(RESULTS/'resolution.csv').query("space=='latent'")
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.17),gridspec_kw={'wspace':.22})
    for ax,d,title in zip(axes,('platform','spring'),('Platform','Spring')):
        for m,c,marker,label in [('matrix',GREEN,'o','Matrix'),('add',RUST,'s','Additive'),
                                   ('learned',BLUE,'^','Learned recursion'),('trace',INK,'D','Trace')]:
            p = df[(df.domain==d)&(df.method==m)].sort_values('log_shift')
            x = p.log_shift.to_numpy()
            ax.plot(x,100*p.certified,lw=1.25,marker=marker,ms=4,color=c,
                    label=label,alpha=.89,markerfacecolor='white',markeredgewidth=1.2)
        ax.set_xscale('log')
        ax.set_xticks(x,[f'{a:g}' for a in x])
        ax.minorticks_off()
        ax.set_ylim(-4,105)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis='y',color='#D7E5E5',lw=.6)
        ax.set_xlabel('Log scale change per version',fontsize=8)
        ax.set_title(title,loc='left',weight='bold',fontsize=9)
    axes[0].set_ylabel('Passing all five positions (%)',fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,
               bbox_to_anchor=(.5,1.22),fontsize=8)
    finish(fig,'memory-resolution')


def evidence():
    # One physical family chosen by index. The sensor response changes location.
    h, g, reveal = experiment('platform', 1024, 79970)
    y = reveal()
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.03),gridspec_kw={'wspace':.38,'width_ratios':[1.15,1]})
    diff = np.linalg.norm(h[:,1,0]-h[:,0,0],axis=-1)
    assert np.array_equal(diff>0,np.eye(5,7,k=1,dtype=bool))
    a.imshow(diff>0,cmap=matplotlib.colors.ListedColormap(['#E8EFF1',RUST]),aspect='auto')
    a.set_xticks(np.arange(7),list('1234567'))
    a.set_yticks(np.arange(5),list('23456'))
    a.set_ylabel('Location of change')
    a.set_xlabel('Observed history')
    for idx in np.arange(.5,6.6,1):
        a.axvline(idx,lw=1.6,color='white')
        a.axhline(idx,lw=1.6,color='white')
    a.set_ylim(4.5,-.5)
    a.set_title('Which input differs?',loc='left',weight='bold',fontsize=9)
    for k,color,label in [(0,INK,'Lower gain'),(1,GREEN,'Higher gain')]:
        traj = y[k,0,0].reshape(8,2)
        b.plot(np.arange(1,9)/10,100*np.linalg.norm(traj,axis=1),marker='o',ms=3.5,
               color=color,label=label,lw=1.6)
    b.set_xticks([.2,.4,.6,.8])
    b.set_xlabel('Time (s)')
    b.set_ylabel('Displacement (cm)')
    b.grid(axis='y',lw=.5,color='#CBD9DF')
    b.legend(loc='upper left',frameon=False,fontsize=7.5)
    b.set_title('Same two query futures',loc='left',weight='bold',fontsize=9)
    finish(fig,'memory-evidence')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--figures',type=Path,default=ROOT/'paper')
    out = cli.parse_args().figures
    out.mkdir(exist_ok=True,parents=True)
    chain()
    paired()
    resolution()
    evidence()
