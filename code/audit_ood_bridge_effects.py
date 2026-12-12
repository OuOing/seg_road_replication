"""Post-hoc OOD audit of the already defined single-bridge functional event."""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.metrics import average_precision_score

from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from component_damage_audit import ConnectivityDamageCounter
from edge_projection_controls import node_first_edge_fallback
from prepare_wildroad_validation import plain_graph
from single_bridge_effects import cross_bridge_effect


OUT = Path('experiments/results/2026-12-12/ood_bridge_effects')
RUN = Path('runs/ood_bridge_effects')
PLAN = Path('experiments/2026-12-12_ood_bridge_diagnostic_plan.md')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def grouped_queries(pool,comp,matched,reference,count,reference_components,controls):
    """Reuse only quantities invariant within one original component pair."""
    groups={}
    for j,row in enumerate(pool):
        a,b=int(row['first']),int(row['last'])
        if comp[a]>comp[b]:a,b=b,a
        groups.setdefault((int(comp[a]),int(comp[b])),[]).append((j,row,a,b))
    for (ca,cb),items in sorted(groups.items()):
        left=np.flatnonzero(comp[matched]==ca);right=np.flatnonzero(comp[matched]==cb)
        ref=reference[np.ix_(left,right)]
        counter=ConnectivityDamageCounter(count,comp[matched],reference_components,controls)
        added,_=counter.link(ca,cb)
        for j,row,a,b in items:yield j,row,a,b,left,right,ref,added


def main(grouped=False):
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    if (OUT/'attempt.json').exists():raise FileExistsError('One bounded diagnostic attempt; explicit review needed before any resume')
    parent_file=Path('experiments/results/2026-12-11/ood_holdout/summary.json')
    score_file=parent_file.with_name('candidates.csv.gz')
    parent=json.loads(parent_file.read_text());assert len(parent['records'])==13
    inventory_file=Path('experiments/results/2026-12-12/ood_bridge_inventory/summary.json')
    inventory=json.loads(inventory_file.read_text()) if grouped else None
    if grouped:assert inventory['source_count']==13 and inventory['original_matrix_bounds_passed']
    limit=180 if grouped else 300
    with gzip.open(score_file,'rt',newline='') as f:scores=list(csv.DictReader(f))
    assert len(scores)==parent['all_candidate_count']
    (OUT/'attempt.json').write_text(json.dumps({'plan_sha256_lf':hashlib.sha256(PLAN.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        'parent_sha256':sha(parent_file),'scores_sha256':sha(score_file),'cpu_budget_seconds':limit,'grouped_implementation':grouped,
        'inventory_sha256':sha(inventory_file) if grouped else None,'scope':'Post-hoc fixed-definition diagnostic; outcomes not used for training'},indent=2))
    records=[];rows=[]
    def hard_stop():
        try:(OUT/'failure.json').write_text(json.dumps({'status':'cpu_hard_deadline','budget_seconds':limit,'completed_records':records},indent=2))
        finally:os._exit(124)
    timer=threading.Timer(max(.01,limit-(time.monotonic()-start)),hard_stop);timer.daemon=True;timer.start()
    def budget():
        if time.monotonic()-start>limit:raise TimeoutError('Fixed CPU budget exceeded')
    try:
        for si,record in enumerate(parent['records']):
            budget();begin=time.monotonic();source=record['source'];file=Path('runs/ood_holdout')/source/'baseline.npz'
            assert sha(file)==record['baseline_sha256']
            with np.load(file,allow_pickle=False) as z:points=z['points_rc'];edges=z['accepted_undirected_edges']
            original_graph=weighted_graph(points,edges);_,original_comp=connected_components(original_graph,directed=False);incident=original_graph.getnnz(axis=1)>0
            pool=sorted([r for r in scores if r['source']==source and float(r['score_max'])<=.5 and incident[int(r['first'])] and incident[int(r['last'])] and original_comp[int(r['first'])]!=original_comp[int(r['last'])]],key=lambda r:(int(r['first']),int(r['last'])))
            if grouped:
                expected_inventory=next(r for r in inventory['records'] if r['source']==source)
                assert len(pool)==expected_inventory['pool']
            elif len(pool)>5000:raise ValueError(f'{source}: pool cap exceeded ({len(pool)})')
            gt_file=Path('data/global_scale_ood_holdout')/f'region_{record["tile_id"]}_graph_gt.pickle'
            assert sha(gt_file)==record['gt_sha256']
            truth=clip_reference_graph(plain_graph(gt_file.read_bytes()),[64,64,1984,1984]);gt=np.asarray(truth['nodes']);tg=weighted_graph(gt,truth['edges']);_,gtcomp=connected_components(tg,directed=False)
            original=np.asarray([i for i,x in enumerate(truth['identities']) if x[0]=='node'],dtype=int)
            points,edges,chosen,matched,offsets,match_info=node_first_edge_fallback(points,edges,gt[original])
            controls=original[chosen];n=len(controls);cells=n*(n+len(points))
            if n>5000 or cells>40_000_000:raise ValueError(f'{source}: frozen memory cap exceeded (controls={n}, cells={cells})')
            base=weighted_graph(points,edges);count,comp=connected_components(base,directed=False)
            assert np.array_equal(comp[:len(original_comp)],original_comp)
            reference=np.empty((n,n));distance=np.empty((n,len(points)))
            for first in range(0,n,32):
                budget();stop=min(n,first+32)
                reference[first:stop]=dijkstra(tg,directed=False,indices=controls[first:stop])[:,controls]
                distance[first:stop]=dijkstra(base,directed=False,indices=matched[first:stop])
            if grouped:assert n==expected_inventory['controls'] and cells==expected_inventory['distance_matrix_cells']
            local=[];checks=0;largest_error=0.;counter_pairs=set()
            iterator=grouped_queries(pool,comp,matched,reference,count,gtcomp[controls],controls) if grouped else ((j,row,None,None,None,None,None,None) for j,row in enumerate(pool))
            for j,row,a,b,left,right,ref_cross,added in iterator:
                budget()
                if not grouped:
                    a,b=int(row['first']),int(row['last']);left=np.flatnonzero(comp[matched]==comp[a]);right=np.flatnonzero(comp[matched]==comp[b]);ref_cross=reference[np.ix_(left,right)]
                length=float(np.linalg.norm(points[a]-points[b]));after=distance[left,a,None]+length+distance[right,b][None,:]+offsets[left,None]+offsets[right][None,:]
                effects=cross_bridge_effect(ref_cross,after)
                if not grouped:
                    counter=ConnectivityDamageCounter(count,comp[matched],gtcomp[controls],controls);added,_=counter.link(comp[a],comp[b])
                assert added==effects['new_false_reachable_pairs'];counter_pairs.add(tuple(sorted((int(comp[a]),int(comp[b])))))
                if j<5:
                    actual_graph=weighted_graph(points,[*edges,(a,b)])
                    for first in range(0,len(left),32):
                        budget();ls=left[first:first+32]
                        actual=dijkstra(actual_graph,directed=False,indices=matched[ls])[:,matched[right]]+offsets[ls,None]+offsets[right][None,:]
                        expected=after[first:first+32]
                        assert np.allclose(actual,expected,atol=1e-8,rtol=1e-10)
                        if actual.size:largest_error=max(largest_error,float(np.max(np.abs(actual-expected))))
                    checks+=1
                functional=int(effects['recovered_positive_pairs']>0 and added==0 and effects['maximum_shortening_loss']<=1e-8) if effects['observable'] else None
                gain=int(functional==1 and effects['positive_pair_error_reduction_sum']>1e-12) if effects['observable'] else None
                local.append({'source':source,'first':int(row['first']),'last':int(row['last']),'length_m':length,
                    **{name:float(row[name]) for name in ('score_max','matched_geometry','native_path')},
                    'label4':int(row['label4']),'label8':int(row['label8']),**effects,
                    'functional':functional,'positive_gain_functional':gain,
                    'joint4_finite':int(functional==1 and int(row['label4'])==1) if effects['observable'] else None,
                    'joint4_gain':int(gain==1 and int(row['label4'])==1) if effects['observable'] else None,
                    'left_controls':len(left),'right_controls':len(right),
                    'left_reference_components':len(np.unique(gtcomp[controls[left]])),
                    'right_reference_components':len(np.unique(gtcomp[controls[right]]))})
            local.sort(key=lambda r:(r['first'],r['last']))
            if grouped:assert len(counter_pairs)==expected_inventory['unique_component_pairs']
            item={'source':source,'pool':len(pool),'original_gt_controls':len(original),'matched_gt_controls':n,
                'observable':sum(r['observable'] for r in local),'unobservable':sum(not r['observable'] for r in local),
                'functional_positive':sum(r['functional']==1 for r in local),'joint4_finite':sum(r['joint4_finite']==1 for r in local),
                'joint4_gain':sum(r['joint4_gain']==1 for r in local),'path4_positive':sum(r['label4']==1 for r in local),
                'counter_checks':len(counter_pairs) if grouped else len(local),'candidate_counter_agreements':len(local),'dijkstra_checks':checks,'dijkstra_max_absolute_error':largest_error,
                'baseline_sha256':record['baseline_sha256'],'gt_sha256':sha(gt_file),'distance_matrix_cells':cells,
                'node_first_controls':match_info['old_control_count'],'projected_controls':match_info['new_projected_controls'],
                'matching':{'gt_clipped_ids':controls.tolist(),'predicted_ids':matched.tolist(),'offsets_m':offsets.tolist()},
                'wall_seconds':time.monotonic()-begin}
            (RUN/(source+'.json.gz')).write_bytes(gzip.compress(json.dumps({'record':item,'rows':local}).encode(),mtime=0))
            records.append(item);rows.extend(local);(OUT/'progress.json').write_text(json.dumps({'records':records},indent=2))
            print(json.dumps({k:v for k,v in item.items() if k!='matching'}),flush=True)
            if si==2 and any(r['wall_seconds']>30 or r['dijkstra_checks']!=min(5,r['pool']) for r in records):raise RuntimeError('Frozen first-three resource/integrity gate failed')
        assert len(records)==13
        observed=[r for r in rows if r['observable']];path=[r for r in observed if r['label4']==1];y=np.asarray([r['functional'] for r in observed])
        report={'scope':'Post-hoc OOD fixed-definition single-bridge diagnosis; not untouched method validation, a joint-edit policy or risk guarantee',
            'source_count':13,'grouped_implementation':grouped,'candidate_count':len(rows),'observable':len(observed),'unobservable':len(rows)-len(observed),
            'functional_positive':int(y.sum()),'positive_gain_functional':sum(r['positive_gain_functional']==1 for r in rows),
            'path4_positive_all':sum(r['label4']==1 for r in rows),'path4_positive_observed':len(path),
            'joint4_finite':sum(r['joint4_finite']==1 for r in rows),'joint4_gain':sum(r['joint4_gain']==1 for r in rows),
            'path4_new_false_candidates':sum(r['new_false_reachable_pairs']>0 for r in path),
            'path4_shortening_candidates':sum(r['maximum_shortening_loss']>1e-8 for r in path),
            'path4_false_candidates_with_mixed_side':sum(r['new_false_reachable_pairs']>0 and max(r['left_reference_components'],r['right_reference_components'])>1 for r in path),
            'functional_ranking_ap':{name:float(average_precision_score(y,[r[name] for r in observed])) if len(np.unique(y))==2 else None for name in ('score_max','matched_geometry','native_path')},
            'counter_checks':sum(r['counter_checks'] for r in records),'candidate_counter_agreements':len(rows),'dijkstra_checks':sum(r['dijkstra_checks'] for r in records),
            'records':records,'parent_sha256':sha(parent_file),'scores_sha256':sha(score_file),
            'plan_sha256_lf':hashlib.sha256(PLAN.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'wall_seconds':time.monotonic()-start}
        if rows:
            stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            (OUT/'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode(),mtime=0))
        budget();(OUT/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
    except Exception as e:
        (OUT/'failure.json').write_text(json.dumps({'status':'stopped','type':type(e).__name__,'reason':str(e),'completed_records':records},indent=2));raise
    finally:timer.cancel()


if __name__=='__main__':main()
