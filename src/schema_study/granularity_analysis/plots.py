"""Publication plots consume aggregate counts only. No text or record identifiers."""
from pathlib import Path
import json
import sys


def draw(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    ink='#142D45'
    blue='#155D85'
    gold='#BC531F'
    teal='#148075'
    light='#D6E3EC'
    grey='#53687C'
    plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,
       'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
       'axes.edgecolor':light,'axes.axisbelow':True,'font.family':'DejaVu Sans','pdf.fonttype':42})
    def title(fig,a,b):
        fig.text(.055,.921,a,fontsize=19,weight='bold')
        fig.text(.055,.858,b,fontsize=11.5,color=grey)
    def finish(fig,name,note):
        fig.text(.055,.046,note,color=grey,fontsize=10)
        for ext in ['png','pdf']:
            fig.savefig(out/(name+'.'+ext),dpi=240,facecolor='white')
        plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.8,5.2))
    fig.subplots_adjust(left=.17,bottom=.18,top=.71,right=.97,wspace=.42)
    title(fig,'P0 had higher recall and more false positives than P3',
          'BiomedBERT at E2   /   Paired differences in positive calls, P0 minus P3')
    for a,t,h,col in [(ax,'positive','Recall',blue),(bx,'negative','False-positive rate',gold)]:
        a.set_title(h,loc='left',weight='bold',fontsize=14,pad=11)
        a.axvline(0,color=grey,lw=1)
        a.grid(axis='x',color=light,lw=.7)
        a.axhline(.5,color=light,ls='--')
        for y,k in enumerate(['dev','bc8','test']):
            row=data[k][t]
            lo,hi=np.array(row['ci'])*100
            x=100*row['delta']
            a.plot([lo,hi],[y,y],color=col,lw=2.5,solid_capstyle='round')
            a.scatter([x],[y],s=74,color=col,zorder=3,edgecolor='white')
            a.text(x,y+.17,f'{x:+.1f}  [{lo:.1f}, {hi:.1f}]',ha='center',fontsize=10,color=col,weight='bold')
        a.set_ylim(-.45,2.48)
        a.set_yticks([2,1,0],['BioRED test','BC8','BioRED dev'] if a==ax else [])
        a.set_xlim((-3,35) if a==ax else (-3,12))
        a.set_xlabel('Difference (percentage points)',labelpad=6)
        a.tick_params(length=0,pad=6)
    finish(fig,'paired_detection','Intervals use 2,000 paired document resamples. False positives are defined by the reference annotations.')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8))
    fig.subplots_adjust(left=.09,bottom=.22,top=.72,right=.97,wspace=.28)
    title(fig,'Label entropy and encoding workload rise at different rates',
             'BioRED training   /   37,450 entity arguments from 18,725 candidate pairs at fixed P3')
    h,s,d,x=np.array(data['entity']).T
    i=np.arange(6)
    for a,y,label in [(ax,4.4,'Assignment entropy (bits)'),(bx,385,'Processed tokens per epoch (millions)')]:
        a.set_title(label,loc='left',weight='bold',fontsize=13,pad=10)
        a.set_xticks(i,['E'+str(j) for j in i])
        a.grid(axis='y',color=light,lw=.7)
        a.set_ylim(0,y)
        a.tick_params(length=0,pad=5)
        a.set_xlim(-.55,5.55)
    ax.plot(i,h,color=blue,lw=2,marker='o',ms=8,clip_on=False)
    for j,v in enumerate(h):
        ax.text(j-.14,v+.21,f'{v:.2f}',ha='center',weight='bold',color=blue)
    base=np.zeros(6)
    for vals,col,lab in [(d,teal,'Source'),(s,blue,'Schema'),(x,'#E6A557','Overlap and special tokens')]:
        bx.bar(i,vals/1e6,.63,bottom=base,color=col,label=lab)
        base+=vals/1e6
    bx.legend(frameon=False,loc='upper left',fontsize=10)
    for j,v in enumerate(base):
        bx.text(j,v+7,f'{v:.1f}',ha='center',weight='bold',fontsize=10)
    finish(fig,'entity_workload','Source payload is constant across levels. Counts include every training presentation before any evaluation reuse.')


if __name__=='__main__':
    draw(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
