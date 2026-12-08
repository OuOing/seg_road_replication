"""Plot all predeclared head conditions and completed epochs."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('experiments/results/2026-12-08/target_alignment');s=json.loads((root/'summary.json').read_text())
    states=[s['initial_selection']]+[r['selection'] for r in s['history']]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for name,label in (('gt_bfs','GT queries / BFS target'),('gt_path','GT queries / path target'),('native_path','Predicted queries / path target')):
        for axis,key in zip(axes,('macro_ap','macro_brier')):axis.plot(range(len(states)),[r[name][key] for r in states],marker='o',label=label)
    axes[0].set_ylabel('Source-macro AP (higher is better)');axes[0].set_ylim(.4,.68)
    axes[1].set_ylabel('Source-macro Brier (lower is better)');axes[1].set_ylim(.1,.42)
    for axis in axes:axis.set_xlabel('Complete epoch (0 = shared initialization)');axis.set_xticks(range(len(states)));axis.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('Nine selection sources, frozen features and proposals; four-meter corridor proxy only')
    fig.savefig(root/'matched_head_curves.jpg',dpi=160,pil_kwargs={'quality':85});plt.close(fig)
    print(root/'matched_head_curves.jpg')


if __name__=='__main__':main()
