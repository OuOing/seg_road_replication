"""Make the two verified vector witnesses legible at manuscript figure width."""
import gzip
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback


def main():
    root=Path('experiments/results/2026-12-11');out=root/'manuscript_figures';out.mkdir(exist_ok=True)
    with gzip.open(root/'lightweight_replay/predicted_graphs.json.gz','rt') as stream:bundle=json.load(stream)['sources']
    witness=json.loads((root/'bridge_witnesses/summary.json').read_text())['records']
    selected=[next(r for r in witness if r['source']==source and r['candidate']==edge) for source,edge in (('data84',[365,376]),('data23',[97,308]))]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,r in zip(axes,selected):
        record=bundle[r['source']];file=Path(f'data/wildroad_train/graphs_json/{r["source"]}.json')
        import hashlib
        assert hashlib.sha256(file.read_bytes()).hexdigest()==record['gt_json_sha256']
        raw=json.loads(file.read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist();truth=clip_reference_graph(raw,record['covered_bounds_rc_m']);gt=np.asarray(truth['nodes']);original=[i for i,v in enumerate(truth['identities']) if v[0]=='node']
        points,_,_,_,_,_=node_first_edge_fallback(np.asarray(record['points_rc_m']),record['edges'],gt[original]);route=r['predicted_route_ids'];reference=r['gt_route_ids'];a,b=r['candidate']
        measured=sum(np.linalg.norm(points[x]-points[y]) for x,y in zip(route,route[1:]))+sum(r['endpoint_costs_m']);assert np.isclose(measured,r['after_with_offsets_m'])
        bounds=np.vstack([gt[reference],points[route]]);low=bounds.min(axis=0)-20;high=bounds.max(axis=0)+20
        for x,y in truth['edges']:
            line=gt[[x,y]]
            if np.all(line.max(axis=0)>=low) and np.all(line.min(axis=0)<=high):ax.plot(line[:,1],line[:,0],color='#c2c2c2',lw=1)
        ax.plot(gt[reference,1],gt[reference,0],color='#287a48',lw=3)
        ax.plot(points[route,1],points[route,0],color='#d87923',ls='--',lw=2)
        ax.plot(points[[a,b],1],points[[a,b],0],color='#b52435',lw=3)
        ax.scatter(gt[r['gt_control_ids'],1],gt[r['gt_control_ids'],0],c='black',s=30,zorder=5)
        ax.set_xlim(low[1],high[1]);ax.set_ylim(high[0],low[0]);ax.set_aspect('equal');ax.tick_params(labelsize=12);ax.set_xlabel('Column (m)',fontsize=13);ax.set_ylabel('Row (m)',fontsize=13)
        ax.set_title(f"{r['source']}: {r['reference_m']:.1f} m to {r['after_with_offsets_m']:.1f} m",fontsize=14)
    fig.legend(handles=[Line2D([0],[0],color='#287a48',lw=3,label='GT reference'),Line2D([0],[0],color='#d87923',lw=2,ls='--',label='Edited prediction'),Line2D([0],[0],color='#b52435',lw=3,label='Added candidate')],loc='outside lower center',ncol=3,fontsize=12)
    fig.savefig(out/'bridge_pair.jpg',dpi=180,pil_kwargs={'quality':92});plt.close(fig);print(out/'bridge_pair.jpg')


if __name__=='__main__':main()
