"""Bounded additions to the original graph, with exact matched-control audits."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from clip_reference_graph import clip_reference_graph
from component_damage_audit import ConnectivityDamageCounter
from functional_graph_diagnostics import selected_distances,endpoint_attached_distances,functional_losses


def forest_selection(candidates,component_labels,score_name,limit,minimum=None):
    parent=list(range(int(max(component_labels))+1))
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    selected=[]
    for row in sorted(candidates,key=lambda r:(-float(r[score_name]),int(r['first']),int(r['last']))):
        if len(selected)>=limit:break
        if minimum is not None and float(row[score_name])<=minimum:continue
        a,b=find(int(component_labels[int(row['first'])])),find(int(component_labels[int(row['last'])]))
        if a==b:continue
        parent[b]=a;selected.append(row)
    return selected


def weighted_graph(points,edges):
    edges=np.asarray(sorted(set(tuple(sorted(map(int,e))) for e in edges)),dtype=int).reshape(-1,2)
    if not len(edges):return csr_matrix((len(points),len(points)),dtype=float)
    a,b=edges.T;weights=np.linalg.norm(points[a]-points[b],axis=1)
    assert (weights>0).all()
    return csr_matrix((np.r_[weights,weights],(np.r_[a,b],np.r_[b,a])),shape=(len(points),len(points)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--edge-fallback',action='store_true');args=parser.parse_args()
    start=time.monotonic();out=Path('experiments/results/2026-12-08/bridge_edge_fallback' if args.edge_fallback else 'experiments/results/2026-12-08/bridge_only_pilot');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing bridge diagnostic')
    parent=json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())
    with gzip.open('experiments/results/2026-12-08/alignment_comparison/predictions.csv.gz','rt',newline='',encoding='utf-8') as stream:scores=list(csv.DictReader(stream))
    with gzip.open('experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz','rt',newline='',encoding='utf-8') as stream:labels=list(csv.DictReader(stream))
    lookup={(r['source'],int(r['first']),int(r['last'])):r for r in labels};records=[];reason='complete'
    prior={r['source']:r for r in json.loads(Path('experiments/results/2026-12-08/bridge_only_pilot/summary.json').read_text())['records']} if args.edge_fallback else {}
    for index,record in enumerate(parent['records']):
        if time.monotonic()-start>300:reason='budget';break
        begin=time.monotonic();source=record['source'];file=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['cache_sha256']
        with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
        base_graph=weighted_graph(points,edges);count,base_components=connected_components(base_graph,directed=False)
        incident=np.asarray(base_graph.getnnz(axis=1))>0
        current=[r for r in scores if r['source']==source]
        pool=[r for r in current if float(r['baseline'])<=.5 and incident[int(r['first'])] and incident[int(r['last'])] and base_components[int(r['first'])]!=base_components[int(r['last'])]]
        c=forest_selection(pool,base_components,'native_path',10,.5);k=len(c)
        strategies={'native_path':c,'baseline_rank':forest_selection(pool,base_components,'baseline',k),
                    'geometry_rank':forest_selection(pool,base_components,'matched_geometry',k)}
        assert all(len(s)==k for s in strategies.values())
        scale=np.asarray(record['actual_gsd_yx']);gh,gw=record['model_hw'];raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist()
        truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]])
        gt_points=np.asarray(truth['nodes']);truth_graph=weighted_graph(gt_points,truth['edges']);_,gt_components=connected_components(truth_graph,directed=False)
        original=np.asarray([i for i,identity in enumerate(truth['identities']) if identity[0]=='node'],dtype=int)
        active=np.flatnonzero(incident)
        if not len(active):raise ValueError('No active base nodes for fixed matching')
        distance,nearest=cKDTree(points[active]).query(gt_points[original]);keep=distance<=4
        controls=original[keep];matched=active[nearest[keep]];offsets=distance[keep]
        projection=None;old_count=len(controls);old_baseline=None
        if args.edge_fallback:
            from edge_projection_controls import node_first_edge_fallback
            old_baseline=endpoint_attached_distances(selected_distances(base_graph,matched),offsets)
            old_length=float(base_graph.sum()/2);original_vertex_count=len(points)
            points,edges,target_indices,matched,offsets,projection=node_first_edge_fallback(points,edges,gt_points[original],4.)
            controls=original[target_indices];base_graph=weighted_graph(points,edges)
            count_after,components_after=connected_components(base_graph,directed=False)
            assert count_after==count and np.array_equal(components_after[:original_vertex_count],base_components)
            base_components=components_after
            assert abs(float(base_graph.sum()/2)-old_length)<1e-7
            assert controls[:old_count].tolist()==[r['gt_clipped_id'] for r in prior[source]['matching']]
        result={'source':source,'full_original_gt_nodes':len(raw['nodes']),'clipped_gt_nodes':len(gt_points),'clipped_original_gt_nodes':len(original),
                'matched_gt_nodes':len(controls),'unmatched_clipped_original_gt_nodes':len(original)-len(controls),'pool':len(pool),'k':k,'conditions':{}}
        if projection is not None:result['edge_fallback']=projection
        if len(controls)<8:result['supported']=False;records.append(result);reason='insufficient_controls';break
        reference=selected_distances(truth_graph,controls);baseline=endpoint_attached_distances(selected_distances(base_graph,matched),offsets)
        if args.edge_fallback:assert np.allclose(baseline[:old_count,:old_count],old_baseline,atol=1e-8,rtol=1e-10)
        initial=ConnectivityDamageCounter(count,base_components[matched],gt_components[controls],controls)
        result['baseline_existing_wrong_pairs']=sum((n*n-sum(v*v for v in group.values()))//2 for n,group in zip(initial.total,initial.labels))
        result['matching']=[{'gt_clipped_id':int(a),'gt_original_id':int(truth['identities'][a][1]),'predicted_id':int(b),'offset_m':float(d)} for a,b,d in zip(controls,matched,offsets)]
        for name,chosen in strategies.items():
            chosen_edges=[(int(r['first']),int(r['last'])) for r in chosen]
            after_graph=weighted_graph(points,[*edges,*chosen_edges]);after=endpoint_attached_distances(selected_distances(after_graph,matched),offsets)
            assert np.all(after<=baseline+1e-8)
            losses=functional_losses(reference,baseline,after);counter=ConnectivityDamageCounter(count,base_components[matched],gt_components[controls],controls);witnesses=[]
            if args.edge_fallback:
                replay=functional_losses(reference[:old_count,:old_count],baseline[:old_count,:old_count],after[:old_count,:old_count])
                previous=prior[source]['conditions'][name]
                assert chosen_edges==[(r['first'],r['last']) for r in previous['selected']]
                for field in ('maximum_loss','positive_pairs','negative_pairs','new_false_reachable_pairs','recovered_positive_pairs','mean_distance_error_improvement'):
                    assert np.isclose(replay[field],previous[field],atol=1e-9,rtol=1e-10),(source,name,field)
                # Verify actual distances too, not only their summary losses.
                original_points=points[:original_vertex_count]
                with np.load(file,allow_pickle=False) as bundle:original_edges=bundle['accepted_undirected_edges']
                original_after=weighted_graph(original_points,[*original_edges,*chosen_edges])
                old_after=endpoint_attached_distances(selected_distances(original_after,matched[:old_count]),offsets[:old_count])
                assert np.allclose(after[:old_count,:old_count],old_after,atol=1e-8,rtol=1e-10)
            for a,b in chosen_edges:
                added,witness=counter.link(base_components[a],base_components[b])
                if added:witnesses.append({'candidate':[a,b],'new_wrong_pairs':added,'gt_clipped_witness':witness})
            assert losses['new_false_reachable_pairs']==counter.new_pairs
            first,last=np.triu_indices(len(controls),1);positive=np.isfinite(reference[first,last])&(reference[first,last]>0)
            lv=losses.pop('loss_vector');losses['maximum_shortening_loss']=float(np.where(positive,lv,0.).max()) if len(lv) else None
            selected=[]
            for row in chosen:
                a,b=int(row['first']),int(row['last']);label=lookup[(source,a,b)]
                selected.append({'first':a,'last':b,'baseline':float(row['baseline']),'native_path':float(row['native_path']),'matched_geometry':float(row['matched_geometry']),
                                 'label4':int(row['label4']),'label8':int(row['label8']),'length_m':float(label['length_m'])})
            losses.update(selected=selected,accepted=len(selected),strict_positive=sum(r['label4'] for r in selected),relaxed_positive=sum(r['label8'] for r in selected),wrong_pair_witnesses=witnesses)
            result['conditions'][name]=losses
        result.update(supported=True,exact_connectivity_replay_passed=True,seconds=time.monotonic()-begin);records.append(result)
        (out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps({'source':source,'matched':len(controls),'pool':len(pool),'k':k,'conditions':{n:{key:r[key] for key in ('strict_positive','recovered_positive_pairs','new_false_reachable_pairs','maximum_loss','maximum_shortening_loss','mean_distance_error_improvement')} for n,r in result['conditions'].items()},'seconds':result['seconds']}),flush=True)
        if index==2 and not all(r.get('supported') and r['seconds']<=30 for r in records):reason='three_source_gate';break
    totals={}
    if len(records)==14 and all(r.get('supported') for r in records):
        for name in ('native_path','baseline_rank','geometry_rank'):
            totals[name]={key:sum(r['conditions'][name][key] for r in records) for key in ('accepted','strict_positive','relaxed_positive','recovered_positive_pairs','new_false_reachable_pairs')}
            totals[name]['mean_source_distance_error_improvement']=float(np.mean([r['conditions'][name]['mean_distance_error_improvement'] for r in records]))
            totals[name]['nonzero_harm_sources']=sum(r['conditions'][name]['maximum_loss']>0 for r in records)
    report={'scope':'Exploratory fourteen-source bridge-only fixed-matching audit, no deployment/risk guarantee','records':records,'totals':totals,'stop_reason':reason,
            'old_control_prefix_replayed':bool(args.edge_fallback),'wall_seconds':time.monotonic()-start,'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_edge_fallback_coverage_plan.md' if args.edge_fallback else 'experiments/2026-12-08_bridge_only_pilot_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'totals':totals,'stop_reason':reason,'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()
