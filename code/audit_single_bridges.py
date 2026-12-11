"""All frozen development bridges: proxy support versus marginal graph effect."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import connected_components,dijkstra
from sklearn.metrics import average_precision_score

from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from component_damage_audit import ConnectivityDamageCounter
from edge_projection_controls import node_first_edge_fallback
from functional_graph_diagnostics import selected_distances,endpoint_attached_distances,functional_losses
from single_bridge_effects import cross_bridge_effect


def read(file):
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--roleout',action='store_true');args=parser.parse_args()
    start=time.monotonic();out=Path('experiments/results/2026-12-11/single_bridge_roleout' if args.roleout else 'experiments/results/2026-12-11/single_bridge');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing single bridge audit')
    parent_file=Path('experiments/results/2026-12-08/alignment_roleout/summary.json' if args.roleout else 'experiments/results/2026-12-08/samroad_fit_cohort/summary.json');parent=json.loads(parent_file.read_text())
    score_file=Path('experiments/results/2026-12-08/alignment_roleout_comparison/predictions.csv.gz' if args.roleout else 'experiments/results/2026-12-08/alignment_comparison/predictions.csv.gz');scores=read(score_file)
    prior=json.loads(Path('experiments/results/2026-12-08/bridge_edge_fallback/summary.json').read_text());prior={r['source']:r for r in prior['records']}
    rows=[];records=[]
    for index,record in enumerate(parent['records']):
        begin=time.monotonic();source=record['source'];file=Path(f'runs/alignment_roleout/{source}/baseline.npz' if args.roleout else f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['baseline_sha256' if args.roleout else 'cache_sha256']
        with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
        base=weighted_graph(points,edges);_,comp=connected_components(base,directed=False);incident=base.getnnz(axis=1)>0
        pool=sorted([r for r in scores if r['source']==source and float(r['baseline'])<=.5 and incident[int(r['first'])] and incident[int(r['last'])] and comp[int(r['first'])]!=comp[int(r['last'])]],key=lambda r:(int(r['first']),int(r['last'])))
        if not args.roleout:assert len(pool)==prior[source]['pool']
        raw_file=Path(f'data/wildroad_train/graphs_json/{source}.json');raw=json.loads(raw_file.read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist()
        scale=np.asarray(record['actual_gsd_yx']);gh,gw=record['model_hw'];truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]])
        gt=np.asarray(truth['nodes']);tg=weighted_graph(gt,truth['edges']);_,gt_comp=connected_components(tg,directed=False)
        original=np.asarray([i for i,v in enumerate(truth['identities']) if v[0]=='node'],dtype=int)
        points,edges,chosen,matched,offsets,_=node_first_edge_fallback(points,edges,gt[original]);controls=original[chosen]
        if not args.roleout:assert controls.tolist()==[r['gt_clipped_id'] for r in prior[source]['matching']]
        base=weighted_graph(points,edges);count,comp=connected_components(base,directed=False)
        reference=selected_distances(tg,controls)
        distance=np.concatenate([dijkstra(base,directed=False,indices=matched[a:a+32]) for a in range(0,len(matched),32)])
        baseline=endpoint_attached_distances(distance[:,matched],offsets)
        local=[];checks=0
        for j,row in enumerate(pool):
            if time.monotonic()-start>300:raise TimeoutError('Five-minute single-bridge budget')
            a,b=int(row['first']),int(row['last']);left=np.flatnonzero(comp[matched]==comp[a]);right=np.flatnonzero(comp[matched]==comp[b])
            length=float(np.linalg.norm(points[a]-points[b]));new=distance[left,a,None]+length+distance[right,b][None,:]+offsets[left,None]+offsets[right][None,:]
            effects=cross_bridge_effect(reference[np.ix_(left,right)],new)
            counter=ConnectivityDamageCounter(count,comp[matched],gt_comp[controls],controls);added,witness=counter.link(comp[a],comp[b])
            assert added==effects['new_false_reachable_pairs']
            if j<5:
                actual=endpoint_attached_distances(selected_distances(weighted_graph(points,[*edges,(a,b)]),matched),offsets)
                loss=functional_losses(reference,baseline,actual)
                assert np.allclose(actual[np.ix_(left,right)],new,atol=1e-8,rtol=1e-10)
                assert loss['new_false_reachable_pairs']==added and loss['recovered_positive_pairs']==effects['recovered_positive_pairs']
                first,last=np.triu_indices(len(controls),1);pos=np.isfinite(reference[first,last])&(reference[first,last]>0)
                assert np.isclose(np.where(pos,loss['loss_vector'],0).max(),effects['maximum_shortening_loss'],atol=1e-8)
                checks+=1
            item={'source':source,'first':a,'last':b,'length_m':length,**{k:float(row[k]) for k in ('baseline','matched_geometry','native_path')},
                  'label4':int(row['label4']),'label8':int(row['label8']),**effects}
            for tolerance,label in ((1e-8,'strict'),(.01,'tol01'),(.05,'tol05')):
                item['beneficial_'+label]=int(effects['recovered_positive_pairs']>0 and added==0 and effects['maximum_shortening_loss']<=tolerance) if effects['observable'] else None
            local.append(item)
        rows.extend(local);r={'source':source,'pool':len(pool),'matched_gt_controls':len(controls),'observable':sum(v['observable'] for v in local),
            'beneficial_strict':sum(v['beneficial_strict']==1 for v in local),'dijkstra_checks':checks,'counter_checks':len(pool),'gt_sha256':hashlib.sha256(raw_file.read_bytes()).hexdigest(),'seconds':time.monotonic()-begin}
        records.append(r);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(r),flush=True)
        if index==2 and any(r['seconds']>30 or r['dijkstra_checks']!=min(5,r['pool']) for r in records):raise RuntimeError('Three-source expansion gate failed')
    assert len(records)==(11 if args.roleout else 14) and len(rows)==(632 if args.roleout else 2914)
    observed=[r for r in rows if r['observable']];y=np.asarray([r['beneficial_strict'] for r in observed]);matrix=[[0,0],[0,0]]
    for row in observed:matrix[row['label4']][row['beneficial_strict']]+=1
    report={'scope':'Frozen source-role functional proxy audit; single-edge marginal effects on matched controls only; no risk guarantee','records':records,
        'candidate_count':len(rows),'observable':len(observed),'unobservable':len(rows)-len(observed),'beneficial_strict':int(y.sum()),
        'path4_rows_functional_columns':matrix,'functional_ranking_ap':{name:float(average_precision_score(y,[r[name] for r in observed])) if len(np.unique(y))==2 else None for name in ('baseline','matched_geometry','native_path')},
        'tolerance_beneficial_counts':{key:sum(r['beneficial_'+key]==1 for r in observed) for key in ('strict','tol01','tol05')},
        'functional_learning_gate':bool(sum(r['beneficial_strict']>0 for r in records)>=8 and y.sum()>=30),'wall_seconds':time.monotonic()-start,
        'parent_sha256':hashlib.sha256(parent_file.read_bytes()).hexdigest(),'scores_sha256':hashlib.sha256(score_file.read_bytes()).hexdigest(),
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_functional_roleout_plan.md' if args.roleout else 'experiments/2026-12-11_single_bridge_counterfactual_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0));(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)


if __name__=='__main__':main()
