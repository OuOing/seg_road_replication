"""Render the completed domain training history without repeating inference."""

import json
import os
from pathlib import Path

import numpy as np


def main():
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path('experiments/results/2026-12-07/wildroad_finetune')
    summary=json.loads((root/'summary.json').read_text())
    rows=summary['epochs']
    epochs=[0]+[r['epoch'] for r in rows]
    validation=[summary['initialization_metrics']['iou']]+[r['selection']['iou'] for r in rows]
    losses=[summary['initialization_metrics']['loss']]+[r['selection']['loss'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    axes[0].plot(epochs,validation,'o-',label='Source-held selection, threshold 0.5')
    axes[0].plot(epochs[1:],[r['train']['iou'] for r in rows],'s--',label='Fitting windows, training mode')
    axes[0].set_ylabel('Centerline-band IoU')
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs,losses,'o-',label='Selection loss')
    axes[1].plot(epochs[1:],[r['train']['loss'] for r in rows],'s--',label='Fitting loss')
    axes[1].set_ylabel('Joint loss');axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel('Completed epoch (0 = initialization)');ax.grid(alpha=.2);ax.set_xticks(epochs)
    fig.suptitle('Recovered WildRoad subset: 61 fitting / 9 selection sources\nFixed three-pixel centerline-band labels; not graph or turn accuracy',fontsize=11)
    fig.savefig(root/'learning_curve.jpg',dpi=130)
    plt.close(fig)
    native=Path('experiments/results/2026-12-07/adapted_native_graphs/summary.json')
    if not native.exists():
        return
    graph=json.loads(native.read_text())
    records=graph['source_records']
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,kind,title in zip(axes,('apls','topo'),('Author APLS','Author TOPO-F1')):
        baseline=[];adapted=[]
        for row in records:
            key='mean' if kind=='apls' else 'f1'
            old=row['initialization_threshold_point7']['prediction_'+kind].get('value')
            new=next(c for c in row['adapted_conditions'] if c['threshold']==.7).get(kind,{}).get('value')
            baseline.append(old[key] if old else np.nan)
            adapted.append(new[key] if new else np.nan)
        x=np.arange(len(records))
        ax.bar(x-.18,baseline,.36,label='Initialization')
        ax.bar(x+.18,adapted,.36,label='Adapted')
        ax.set_xticks(x,[r['source'] for r in records]);ax.set_title(title);ax.set_ylim(0,1)
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
        if np.isnan(adapted).any():
            ax.text(.5,.85,'Missing metric retained as undefined',transform=ax.transAxes,ha='center',fontsize=8)
    fig.suptitle('Three fixed full development images / shared threshold 0.7 / no graph repair')
    fig.savefig(native.parent/'graph_comparison.jpg',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    main()
