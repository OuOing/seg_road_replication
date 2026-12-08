"""Plot fixed full-image previews from saved predictions and reference graphs."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image

from clip_reference_graph import clip_reference_graph
from prepare_wildroad_validation import plain_graph


def main():
    out=Path('experiments/results/2026-12-08/samroad_evaluation');out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(3,3,figsize=(12,12),layout='constrained')
    for i,number in enumerate((2500,2501,2502)):
        image=np.array(Image.open(f'data/global_scale_pilot/region_{number}_sat.png').convert('RGB'))
        graph=clip_reference_graph(plain_graph(Path(f'data/global_scale_pilot/region_{number}_graph_gt.pickle').read_bytes()),(64,64,1984,1984))
        predicted=json.loads(Path(f'runs/samroad_full/{number}/prediction.json').read_text())
        cache=np.load(f'runs/samroad_full/{number}/prediction.npz',allow_pickle=False)
        for j,current in enumerate((graph,None,predicted)):
            axes[i,j].imshow(image)
            if current is not None and len(current['edges']):
                nodes=np.array(current['nodes'])[:,::-1];segments=nodes[np.array(current['edges'])]
                axes[i,j].add_collection(LineCollection(segments,colors='#30ff80' if j==0 else '#ffb42c',linewidths=.7))
            if j==1:axes[i,j].imshow(np.ma.array(cache['probability'][:,:,1],mask=~cache['covered']),cmap='magma',vmin=0,vmax=1,alpha=.85)
            axes[i,j].set_xlim(0,2048);axes[i,j].set_ylim(2048,0);axes[i,j].axis('off')
        axes[i,0].set_title(f'{number}: clipped reference graph')
        axes[i,1].set_title('Road probability / uncovered border masked')
        axes[i,2].set_title(f'Author-threshold output: {len(predicted["nodes"])} nodes / {len(predicted["edges"])} edges')
    fig.savefig(out/'full_image_diagnostics.jpg',dpi=150);plt.close(fig)
    print(out/'full_image_diagnostics.jpg')


if __name__=='__main__':main()
