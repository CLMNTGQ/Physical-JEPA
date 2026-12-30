"""Render the two-known-world diagnostic from fixed_pairs.csv."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, INK, SOFT = '#205E83', '#C14A13', '#172434', '#536575'


def draw():
    with (ROOT/'results/fixed_pairs.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['domain']=='all' and
                r['speeds']=='both' and r['ms'] in ('40','60')]
    assert len(rows)==2 and len({r['family'] for r in rows})==1
    plt.rcParams.update({'svg.hashsalt':'physical-jepa-cycle23','svg.fonttype':'none',
                         'text.color':INK, 'font.family':'DejaVu Sans'})
    fig, axes = plt.subplots(2, 1, figsize=(11,4.9), sharex=True)
    fig.subplots_adjust(left=.15,right=.72,bottom=.18,top=.72,hspace=.33)
    fig.text(.028,.90,'One more reading per trace separates these two systems',fontsize=18,weight='bold')
    fig.text(.028,.819,'Equal prior probabilities   /   Two reference speeds   /   Signed displacement at 200 ms',
             color=SOFT,fontsize=11)
    x = np.linspace(-13,13,401)
    for ax, row in zip(axes,rows,strict=True):
        d = float(row['joint_sd'])
        ax.axvline(0,color='#808896',lw=1,ls=(0,(3,3)))
        for key, mu, color in [('origin_mm',-d/2,BLUE), ('match_mm',d/2,ORANGE)]:
            y = np.exp(-.5*(x-mu)**2)/np.sqrt(2*np.pi)
            ax.fill_between(x,y,0,color=color,alpha=.12,edgecolor='none')
            ax.plot(x,y,color=color,lw=2.3)
        ax.text(-.04,.5,row['ms']+' ms',ha='right',va='center',transform=ax.transAxes,
                fontsize=14,weight='bold')
        ax.set(xlim=(-13,13),ylim=(0,.45),yticks=[],xticks=[-12,-8,-4,0,4,8,12])
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#C5D0D9')
        ax.tick_params(colors=SOFT,length=0,labelsize=10,pad=6)
        ax.text(1.05,.72,'Ideal classification error',fontsize=10,color=SOFT,transform=ax.transAxes)
        error = 10**(float(row['log10_error'])+2)
        value = f'{error:.1f}%' if error>=.01 else '< 0.01%'
        ax.text(1.05,.30,value,fontsize=20,weight='bold',transform=ax.transAxes)
    axes[1].set_xlabel('Projection along the mean difference (noise SDs)',fontsize=10,color=SOFT,labelpad=9)
    for x0, c, key, title in [(.028,BLUE,'origin_mm','Spring off'),(.30,ORANGE,'match_mm','Spring on')]:
        fig.text(x0,.746,f"{title}    {float(rows[0][key]):.2f} mm",color=c,fontsize=11,weight='bold')
    fig.savefig(ROOT/'overlap.svg',metadata={'Date':None,'Title':'Two projected Gaussian densities per cutoff'})
    return fig


if __name__ == '__main__':
    draw()
