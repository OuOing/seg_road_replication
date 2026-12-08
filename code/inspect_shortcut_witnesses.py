"""Reconstruct saved maximum-distance witnesses on the same frozen graphs."""
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from functional_graph_diagnostics import pixel_edge_universe


def main():
    start=time.monotonic();base=Path('experiments/results/2026-12-07')
    def read(path):
        with path.open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))
    rows=read(base/'tolerance_fit/per_candidate.csv');scores=read(base/'tolerance_models/oof_predictions.csv')
    paths=[json.loads(s) for s in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    meta={r['source']:r for r in json.loads((base/'tolerance_fit/summary.json').read_text())['records']}
    records={r['source']:r for r in json.loads(Path('experiments/results/2026-12-08/all_matched_distances/full14/summary.json').read_text())['records']}
    out=Path('experiments/results/2026-12-08/shortcut_witnesses');out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained');saved=[]
    for axis,source in zip(axes,('data54','data57','data84')):
        if time.monotonic()-start>120:raise TimeoutError('Witness reconstruction budget')
        record=records[source];witness=record['conditions']['ternary_route'][-1]['shortening_witness']
        candidates=[i for i,r in enumerate(rows) if r['source']==source and r['predicted_connected']=='0']
        chosen={name:sorted(candidates,key=lambda i:(-float(scores[i][name]),i))[:20] for name in ('strict_binary','ternary_route')}
        union=sorted(set(i for group in chosen.values() for i in group));positions={i:j for j,i in enumerate(union)}
        probability=np.load(f'runs/graph_corridor_candidates/{source}.npy');mask=probability>=.7;h,w=mask.shape
        oh,ow=meta[source]['original_hw'];scale=np.array([oh*.3/h,ow*.3/w])
        universe=pixel_edge_universe(mask,[paths[i]['path_grid_rc'] for i in union],scale)
        active=np.zeros(len(universe['weights']),dtype=bool);active[universe['base_edges']]=True
        accepted=[i for i in chosen['ternary_route'] if float(scores[i]['ternary_route'])>0]
        for index in accepted:active[universe['candidate_edges'][positions[index]]]=True
        u,v,weights=universe['u'][active],universe['v'][active],universe['weights'][active]
        graph=csr_matrix((np.r_[weights,weights],(np.r_[u,v],np.r_[v,u])),shape=(universe['count'],universe['count']))
        truth=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());nodes=np.array(truth['nodes']);meters=nodes*.3
        foreground=np.flatnonzero(mask);fgpoints=np.column_stack(np.divmod(foreground,w))*scale
        first,last=witness['original_nodes'];offset,nearest=cKDTree(fgpoints).query(meters[[first,last]])
        controls=universe['mapping'][foreground[nearest]]
        distance,previous=dijkstra(graph,directed=False,indices=int(controls[0]),return_predecessors=True)
        assert np.isclose(distance[controls[1]],witness['after_m'])
        recovered=[int(controls[1])]
        while recovered[-1]!=controls[0]:
            parent=int(previous[recovered[-1]])
            if parent<0:raise ValueError('Broken shortest-path witness')
            recovered.append(parent)
        recovered=recovered[::-1]
        proposed=np.column_stack(np.divmod(universe['vertices'][recovered],w))*scale/.3
        native=nx.Graph();native.add_nodes_from(range(len(nodes)))
        for a,b in truth['edges']:native.add_edge(a,b,weight=float(np.linalg.norm(meters[a]-meters[b])))
        route=nx.shortest_path(native,first,last,weight='weight');ref=nodes[route]
        length=nx.path_weight(native,route,'weight');assert np.isclose(length,witness['reference_m'])
        outside=(ref[:,0]<0)|(ref[:,0]>=oh)|(ref[:,1]<0)|(ref[:,1]>=ow)
        image=np.array(Image.open(f'data/wildroad_train/raw/{source}.jpg').convert('RGB'))
        combined=np.vstack([ref,proposed]);low=combined.min(0)-40;high=combined.max(0)+40
        y0,x0=np.maximum(0,np.floor(low).astype(int));y1,x1=np.minimum([oh,ow],np.ceil(high).astype(int))
        axis.imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
        axis.plot(ref[:,1],ref[:,0],color='#25e570',linewidth=2,label='GT reference shortest route')
        axis.plot(proposed[:,1],proposed[:,0],color='#ff603c',linewidth=2,label='After-addition shortest route')
        axis.scatter(nodes[[first,last],1],nodes[[first,last],0],s=35,c='#f6f63b',edgecolors='black',zorder=5,label='Original GT endpoints')
        axis.set_xlim(x0,x1);axis.set_ylim(y1,y0);axis.set_aspect('equal');axis.axis('off')
        axis.set_title(f'{source}: GT {length:.1f} m / after {distance[controls[1]]:.1f} m\nFixed matching offsets: {offset.sum():.2f} m')
        saved.append({'source':source,'original_nodes':[first,last],'gt_route_node_ids':route,'gt_reference_m':length,
                      'after_m':float(distance[controls[1]]),'endpoint_offsets_m':offset.tolist(),
                      'gt_route_outside_image_nodes':int(outside.sum()),'gt_route_nodes':len(route),
                      'after_path_grid_rc':(np.column_stack(np.divmod(universe['vertices'][recovered],w))).tolist(),
                      'crop_rc_bounds':[int(y0),int(x0),int(y1),int(x1)],'distance_replay_passed':True})
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
    fig.suptitle('Post-hoc witness inspection: same fixed paths and GT identities; no new repair policy')
    fig.savefig(out/'reconstructed_witnesses.jpg',dpi=140,pil_kwargs={'quality':80});plt.close(fig)
    (out/'summary.json').write_text(json.dumps({'scope':'Three preselected post-hoc maximum-distance witnesses; not a frequency estimate',
                                              'records':saved,'seconds':time.monotonic()-start},indent=2))
    print(json.dumps({'sources':len(saved),'all_replayed':all(r['distance_replay_passed'] for r in saved),'gt_outside_nodes':[r['gt_route_outside_image_nodes'] for r in saved]}))


if __name__=='__main__':main()
