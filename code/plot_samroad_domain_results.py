"""Render domain learning and paired full-image predictions from fixed caches."""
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


def main():
    root=Path('experiments/results/2026-12-08');training=json.loads((root/'samroad_domain_decoder/summary.json').read_text())
    history=[training['initialization']]+[r['selection'] for r in training['history']]
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    axes[0].plot(range(len(history)),[r['road_iou'] for r in history],marker='o');axes[0].set_ylabel('Selection centerline-band IoU');axes[0].set_ylim(0,.4)
    axes[1].plot(range(len(history)),[r['topology_f1'] for r in history],marker='o',color='#a06435');axes[1].set_ylabel('GT-sampled query F1');axes[1].set_ylim(.97,1)
    for axis in axes:axis.set_xlabel('Epoch (0 = published initialization)');axis.grid(alpha=.2)
    fig.suptitle('Frozen encoder, 61 fit / 9 selection sources; query F1 is not predicted-graph quality')
    fig.savefig(root/'samroad_domain_decoder/learning.jpg',dpi=160,pil_kwargs={'quality':85});plt.close(fig)
    inference=json.loads((root/'samroad_domain_graphs/inference.json').read_text());meta={(r['source'],r['condition']):r for r in inference['records']}
    fig,axes=plt.subplots(3,3,figsize=(12,8.7),layout='constrained')
    for i,source in enumerate(('data154','data155','data156')):
        original=Image.open(f'data/wildroad_validation/raw/{source}.jpg').convert('RGB');width,height=original.size
        preview=np.array(original.resize((800,round(800*height/width)),Image.Resampling.BILINEAR));extent=(0,width*.3,height*.3,0)
        raw=json.loads(Path(f'data/wildroad_validation/graphs_json/{source}.json').read_text());raw['nodes']=(np.array(raw['nodes'])*.3).tolist()
        truth=clip_reference_graph(raw,meta[(source,'initial')]['covered_rectangle_meters'])
        for j,name in enumerate(('gt','initial','adapted')):
            graph=truth if name=='gt' else json.loads(Path(f'runs/samroad_domain_graphs/{source}/{name}/prediction_meters.json').read_text())
            axes[i,j].imshow(preview,extent=extent)
            if graph['edges']:
                nodes=np.asarray(graph['nodes'])[:,::-1]
                axes[i,j].add_collection(LineCollection(nodes[np.array(graph['edges'])],colors='#38ff72' if name=='gt' else '#ffc14d',linewidths=.7))
            axes[i,j].set_xlim(0,width*.3);axes[i,j].set_ylim(height*.3,0);axes[i,j].axis('off')
            axes[i,j].set_title(f'{source}: {name}, {len(graph["edges"])} edges')
    fig.suptitle('Same physical coverage and author thresholds; previously viewed development sources')
    fig.savefig(root/'samroad_domain_graphs/paired_graphs.jpg',dpi=140,pil_kwargs={'quality':80});plt.close(fig)
    print('Domain plots exported')


if __name__=='__main__':main()
