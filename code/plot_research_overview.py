"""Export the completed positive and negative evidence as a scientific figure."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('experiments/results/2026-12-08');out=root/'research_overview';out.mkdir(exist_ok=True)
    load=lambda name:json.loads((root/name/'summary.json').read_text())
    comparisons=[load('alignment_comparison'),load('alignment_roleout_comparison')]
    policy=load('policy_conditioning')['cohorts'];old=load('bridge_only_pilot');extended=load('bridge_edge_fallback')
    models=('baseline','matched_platt','matched_geometry','native_path');labels=('Original','Platt','Geometry','Path head')
    colors=('#8c8c8c','#e5a34b','#58a58b','#476baf');x=np.arange(2);width=.19
    fig,axes=plt.subplots(2,2,figsize=(11.6,8),layout='constrained')
    for ax,key,title in ((axes[0,0],'ap','(a) Fixed-query path ranking'),(axes[0,1],'brier','(b) Fixed-query probability error')):
        for i,(model,label,color) in enumerate(zip(models,labels,colors)):
            values=[c['models'][model]['strict'][key] for c in comparisons]
            bars=ax.bar(x+(i-1.5)*width,values,width,color=color,label=label)
            ax.bar_label(bars,fmt='%.3f',fontsize=8)
        ax.set_xticks(x,['14 development sources','11 role-out sources']);ax.set_title(title,loc='left',fontsize=11)
        ax.set_ylabel('AP (higher is better)' if key=='ap' else 'Brier (lower is better)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_ylim(0,.65 if key=='ap' else .39)
    axes[0,0].legend(ncol=2,fontsize=8,loc='upper left')
    ax=axes[1,0]
    for i,(field,label,color) in enumerate((('baseline_components_including_isolates','Original graph',colors[0]),('selected_components_including_isolates','Path head, same edge count',colors[3]))):
        values=[policy[c]['aggregate_structural_counts']['native_same_k'][field] for c in ('development14','roleout11')]
        bars=ax.bar(x+(i-.5)*.32,values,.32,color=color,label=label);ax.bar_label(bars,fontsize=9)
    ax.set_xticks(x,['14 development sources','11 role-out sources']);ax.set_ylabel('Sum of graph components, including isolated nodes');ax.set_ylim(0,2100)
    ax.set_title('(c) Direct replacement fragments the graph',loc='left',fontsize=11);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax=axes[1,1];x=np.arange(3);strategies=('native_path','baseline_rank','geometry_rank')
    for i,(result,label,color) in enumerate(((old,'Original node controls','#c6c6c6'),(extended,'Node controls + edge fallback','#67599a'))):
        values=[result['totals'][s]['new_false_reachable_pairs'] for s in strategies]
        bars=ax.bar(x+(i-.5)*.32,values,.32,label=label,color=color);ax.bar_label(bars,fontsize=9)
    ax.set_xticks(x,['Path head','Original rank','Geometry rank']);ax.set_ylabel('New cross-reference-component pairs');ax.set_ylim(0,96)
    ax.set_title('(d) Fixed 14 additions: coverage changes detected harm',loc='left',fontsize=11);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Path confidence, graph decisions and evaluation coverage',fontsize=15)
    fig.supxlabel('Four-meter corridor proxy; recovered WildRoad subset; development diagnostics, no deployment guarantee',fontsize=9)
    for suffix in ('jpg','svg'):fig.savefig(out/('overview.'+suffix),dpi=180,**({'pil_kwargs':{'quality':90}} if suffix=='jpg' else {}))
    svg=out/'overview.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plt.close(fig);print(out/'overview.jpg')


if __name__=='__main__':main()
