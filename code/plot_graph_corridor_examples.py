"""Post-hoc first eligible example per source, at most three development sources."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    output=Path('experiments/results/2026-12-07/graph_corridor_candidates')
    with (output/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    paths=[json.loads(line) for line in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    selected=[];seen=set()
    for index,row in enumerate(rows):
        if (row['source'] not in seen and row['start_matched']=='True' and row['end_matched']=='True'
            and row['global_reachable']=='True' and row['corridor_feasible']=='False'
            and float(row['geometry_support_fraction'])>=.9):
            selected.append(index);seen.add(row['source'])
        if len(selected)==3:
            break
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig,axes=plt.subplots(len(selected),3,figsize=(12,4*len(selected)),layout='constrained',squeeze=False)
    metadata=[]
    root=Path('data/wildroad_train')
    for r,index in enumerate(selected):
        row,saved=rows[index],paths[index]
        source=row['source']
        path=np.array(saved['path_grid_rc'])
        probability=np.load(Path('runs/graph_corridor_candidates')/(source+'.npy'),allow_pickle=False)
        h,w=probability.shape
        top,left=np.maximum(path.min(0)-32,0)
        bottom,right=np.minimum(path.max(0)+33,[h,w])
        with Image.open(root/'raw'/(source+'.jpg')) as image:
            width,height=image.size
            rgb=image.convert('RGB').resize((w,h),Image.Resampling.BILINEAR).crop((left,top,right,bottom))
        graph=json.loads((root/'graphs_json'/(source+'.json')).read_text())
        nodes=np.array(graph['nodes'])*[h/height,w/width]
        segments=[nodes[[a,b]][:,::-1] for a,b in graph['edges']]
        axes[r,0].imshow(rgb,extent=(left,right,bottom,top))
        axes[r,1].set_facecolor('#222222')
        axes[r,2].imshow(probability[top:bottom,left:right],cmap='magma',vmin=0,vmax=1,extent=(left,right,bottom,top))
        for ax in axes[r]:
            ax.add_collection(LineCollection(segments,colors='#2cba68',linewidths=1.5))
            ax.plot(path[:,1],path[:,0],c='#ff9e19',lw=2)
            ax.scatter(path[[0,-1],1],path[[0,-1],0],s=20,c='#ec31ce',zorder=5)
            ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        axes[r,0].set_title(f"{source}: first eligible candidate / row {index}")
        axes[r,1].set_title(f"GT geometry (green), proposal (orange)\nSample support {float(row['geometry_support_fraction']):.1%}")
        axes[r,2].set_title('Frozen prediction scores\nGlobal GT route exists; no route in 4 m corridor')
        metadata.append({'source':source,'row_index':index,'tile_top':row['tile_top'],'tile_left':row['tile_left'],
                         'pair_index':row['pair_index'],'support':float(row['geometry_support_fraction'])})
    fig.suptitle('Post-hoc first eligible example per source; not verified bridge or annotation-error labels\nWildRoad / Guan et al. / CC BY 4.0 / connection-fit development sources',fontsize=11)
    fig.savefig(output/'corridor_examples.jpg',dpi=115)
    plt.close(fig)
    (output/'example_selection.json').write_text(json.dumps({'rule':'First eligible per source, first three sources; support>=0.9, endpoints matched, global reachable, corridor infeasible','examples':metadata},indent=2),encoding='utf-8')
    print(json.dumps(metadata))


if __name__=='__main__':
    main()
