"""Reconstruct worst supported-path shortcut witnesses without changing labels."""
import hashlib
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
from scipy.sparse.csgraph import connected_components,dijkstra

from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback
from fit_functional_oof import read


def main():
    start=time.monotonic();root=Path('experiments/results/2026-12-11');out=root/'bridge_witnesses';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing witnesses')
    records=[]
    for role,folder in ((False,'single_bridge'),(True,'single_bridge_roleout')):
        rows=read(root/folder/'candidates.csv.gz');chosen=sorted([r for r in rows if r['label4']=='1' and float(r['maximum_shortening_loss'])>1e-8],key=lambda r:(-float(r['maximum_shortening_loss']),r['source'],int(r['first']),int(r['last'])))[:3]
        if not role:
            wrong=sorted([r for r in rows if r['label4']=='1' and int(r['new_false_reachable_pairs'])>0],key=lambda r:(-int(r['new_false_reachable_pairs']),r['source'],int(r['first']),int(r['last'])))
            if wrong:chosen.append({**wrong[0],'_cross_witness':True})
        manifest=json.loads(Path('experiments/results/2026-12-08/alignment_roleout/summary.json' if role else 'experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text());metadata={r['source']:r for r in manifest['records']}
        for case,row in enumerate(chosen):
            if time.monotonic()-start>120:raise TimeoutError('Two-minute witness budget')
            source=row['source'];meta=metadata[source];file=Path(f'runs/alignment_roleout/{source}/baseline.npz' if role else f'runs/samroad_fit_cohort/{source}/prediction.npz')
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==meta['baseline_sha256' if role else 'cache_sha256']
            with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(meta['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
            raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist();scale=np.asarray(meta['actual_gsd_yx']);gh,gw=meta['model_hw']
            truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]]);gt=np.asarray(truth['nodes']);tg=weighted_graph(gt,truth['edges']);original=np.asarray([i for i,v in enumerate(truth['identities']) if v[0]=='node'])
            points,edges,ids,matched,offsets,_=node_first_edge_fallback(points,edges,gt[original]);controls=original[ids];base=weighted_graph(points,edges);_,comp=connected_components(base,directed=False)
            a,b=int(row['first']),int(row['last']);left=np.flatnonzero(comp[matched]==comp[a]);right=np.flatnonzero(comp[matched]==comp[b])
            ref=dijkstra(tg,directed=False,indices=controls[left])[:,controls[right]];da=dijkstra(base,directed=False,indices=a)[matched[left]];db=dijkstra(base,directed=False,indices=b)[matched[right]]
            new=da[:,None]+np.linalg.norm(points[a]-points[b])+db[None,:]+offsets[left,None]+offsets[right][None,:];valid=np.isfinite(ref)&(ref>0);loss=np.zeros(ref.shape);loss[valid]=np.clip(1-new[valid]/ref[valid],0,1)
            cross=bool(row.get('_cross_witness',False))
            if cross:i,j=map(int,np.argwhere(~np.isfinite(ref))[0])
            else:i,j=np.unravel_index(loss.argmax(),loss.shape);assert np.isclose(loss[i,j],float(row['maximum_shortening_loss']),atol=1e-8)
            u,v=left[i],right[j]
            ng=nx.from_scipy_sparse_array(tg);nb=nx.from_scipy_sparse_array(base)
            if cross:assert not nx.has_path(ng,int(controls[u]),int(controls[v]))
            gt_route=[] if cross else nx.shortest_path(ng,int(controls[u]),int(controls[v]),weight='weight');first=nx.shortest_path(nb,int(matched[u]),a,weight='weight');last=nx.shortest_path(nb,b,int(matched[v]),weight='weight')
            route=first+last;pred_length=sum(np.linalg.norm(points[x]-points[y]) for x,y in zip(route,route[1:]))+offsets[u]+offsets[v]
            gt_length=None if cross else sum(np.linalg.norm(gt[x]-gt[y]) for x,y in zip(gt_route,gt_route[1:]));assert np.isclose(pred_length,new[i,j])
            if not cross:assert np.isclose(gt_length,ref[i,j])
            cohort='roleout11' if role else 'development14';stem=f'{cohort}_{case}_{source}_{a}_{b}'
            fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
            bounds=np.vstack([gt[gt_route],points[route]]);low=bounds.min(axis=0)-20;high=bounds.max(axis=0)+20
            for x,y in truth['edges']:
                line=gt[[x,y]]
                if np.all(line.max(axis=0)>=low) and np.all(line.min(axis=0)<=high):ax.plot(line[:,1],line[:,0],color='#bbb',linewidth=1)
            if gt_route:ax.plot(gt[gt_route,1],gt[gt_route,0],color='#287a48',linewidth=3,label='GT shortest route')
            ax.plot(points[route,1],points[route,0],color='#d87923',linewidth=2,linestyle='--',label='Predicted route after addition')
            ax.plot(points[[a,b],1],points[[a,b],0],color='#b52435',linewidth=3,label='Added candidate')
            ax.scatter(gt[[controls[u],controls[v]],1],gt[[controls[u],controls[v]],0],s=35,c='black',zorder=5)
            ax.set_xlim(low[1],high[1]);ax.set_ylim(high[0],low[0]);ax.set_aspect('equal');ax.set_xlabel('Column coordinate (m)');ax.set_ylabel('Row coordinate (m)');ax.legend(fontsize=8)
            caption=f'GT disconnected, added-route {pred_length:.2f} m' if cross else f'GT {gt_length:.2f} m, added-route {pred_length:.2f} m; shortening {loss[i,j]:.1%}'
            ax.set_title(f'{source}: {caption}\nPath proxy supported; not confirmed illegal-turn truth',fontsize=10)
            fig.savefig(out/(stem+'.jpg'),dpi=150);plt.close(fig)
            record={'cohort':cohort,'source':source,'candidate':[a,b],'gt_control_ids':[int(controls[u]),int(controls[v])],'reference_m':gt_length,'after_with_offsets_m':pred_length,
                'absolute_shortening_m':None if cross else gt_length-pred_length,'relative_shortening':None if cross else float(loss[i,j]),'witness_kind':'new_wrong_reachability' if cross else 'shortening','endpoint_costs_m':[float(offsets[u]),float(offsets[v])],
                'gt_route_ids':list(map(int,gt_route)),'predicted_route_ids':list(map(int,route)),'figure':stem+'.jpg'}
            records.append(record);print(json.dumps({k:v for k,v in record.items() if 'route_ids' not in k}),flush=True)
    report={'scope':'Deterministically selected post-hoc geometric witnesses, not new legal-turn truth','records':records,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_bridge_witness_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
