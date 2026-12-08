"""Bounded counterfactual edge additions on the connection-fitting cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from functional_graph_diagnostics import distances,functional_losses,pixel_edge_universe


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-count',type=int,default=32)
    parser.add_argument('--source-limit',type=int,default=14)
    parser.add_argument('--verify-control-prefixes',action='store_true')
    parser.add_argument('--output',default='experiments/results/2026-12-08/functional_damage')
    args=parser.parse_args()
    if not 8<=args.control_count<=512 or not 3<=args.source_limit<=14:
        raise ValueError('Supported bounds: 8..512 controls, 3..14 sources')
    started=time.monotonic()
    base=Path('experiments/results/2026-12-07')
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Existing counterfactual evidence must not be overwritten')
    def read(file):
        with file.open(newline='',encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    rows=read(base/'tolerance_fit/per_candidate.csv')
    scores=read(base/'tolerance_models/oof_predictions.csv')
    paths=[json.loads(s) for s in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    assert len(rows)==len(scores)==len(paths)==2636
    meta={r['source']:r for r in json.loads((base/'tolerance_fit/summary.json').read_text())['records']}
    sources=sorted(meta)[:args.source_limit]
    records=[]
    models=('strict_binary','ternary_route')
    for index,source in enumerate(sources):
        if time.monotonic()-started>600:
            break
        source_start=time.monotonic()
        indices=[i for i,r in enumerate(rows) if r['source']==source and r['predicted_connected']=='0']
        chosen={name:sorted(indices,key=lambda i:(-float(scores[i][name]),i))[:20] for name in models}
        union=sorted(set(i for group in chosen.values() for i in group))
        positions={i:j for j,i in enumerate(union)}
        probability=np.load(Path('runs/graph_corridor_candidates')/(source+'.npy'),allow_pickle=False)
        mask=probability>=.7
        h,w=mask.shape
        oh,ow=meta[source]['original_hw']
        scale=np.array([oh*.3/h,ow*.3/w])
        foreground=np.flatnonzero(mask)
        if not len(foreground):
            records.append({'source':source,'supported':False,'reason':'Empty baseline foreground'})
            continue
        universe=pixel_edge_universe(mask,[paths[i]['path_grid_rc'] for i in union],scale)
        graph=json.loads((Path('data/wildroad_train/graphs_json')/(source+'.json')).read_text())
        nodes=np.asarray(graph['nodes'])*.3
        foreground_points=np.column_stack(np.divmod(foreground,w))*scale
        nearest_distance,nearest=cKDTree(foreground_points).query(nodes)
        edges=np.asarray(graph['edges'],dtype=int)
        degree=np.bincount(edges.ravel(),minlength=len(nodes))
        inside=(nodes[:,0]>=0)&(nodes[:,0]<oh*.3)&(nodes[:,1]>=0)&(nodes[:,1]<ow*.3)
        valid=np.flatnonzero((nearest_distance<=4)&inside&(degree>0))
        seed=int.from_bytes(hashlib.sha256(('functional-controls:'+source).encode()).digest()[:8],'little')
        generator=np.random.default_rng(seed)
        controls=[];original=[];seen=set()
        for node in generator.permutation(valid):
            vertex=int(universe['mapping'][foreground[nearest[node]]])
            if vertex not in seen:
                controls.append(vertex);original.append(int(node));seen.add(vertex)
            if len(controls)==args.control_count:
                break
        if len(controls)<8:
            records.append({'source':source,'supported':False,'reason':'Fewer than eight fixed matched controls','controls':len(controls)})
            continue
        weights=np.linalg.norm(nodes[edges[:,0]]-nodes[edges[:,1]],axis=1)
        truth=csr_matrix((np.concatenate([weights,weights]),(np.concatenate([edges[:,0],edges[:,1]]),np.concatenate([edges[:,1],edges[:,0]]))),shape=(len(nodes),len(nodes)))
        reference=dijkstra(truth,directed=False,indices=original)[:,original]
        baseline=distances(universe,[],controls)
        prefixes=[n for n in (32,64) if n<len(controls)] if args.verify_control_prefixes else []
        for size in prefixes:
            check=dijkstra(truth,directed=False,indices=original[:size])[:,original[:size]]
            assert np.allclose(check,reference[:size,:size])
            assert np.allclose(distances(universe,[],controls[:size]),baseline[:size,:size])
        conditions={}
        for name in models:
            previous=np.zeros(len(controls)*(len(controls)-1)//2)
            cases=[]
            for threshold in (1.,.7,.5,.3,0.):
                accepted=[i for i in chosen[name] if float(scores[i][name])>threshold]
                after=distances(universe,[positions[i] for i in accepted],controls)
                for size in prefixes:
                    assert np.allclose(distances(universe,[positions[i] for i in accepted],controls[:size]),after[:size,:size])
                result=functional_losses(reference,baseline,after)
                assert np.all(result['loss_vector']+1e-8>=previous)
                previous=result.pop('loss_vector')
                if threshold==1.:
                    assert np.allclose(after,baseline) and result['maximum_loss']==0.
                cases.append({'threshold':threshold,'accepted':len(accepted),
                              'proxy_false_min':sum(int(rows[i]['upper_label'])==0 for i in accepted),
                              'proxy_false_max':sum(int(rows[i]['lower_label'])==0 for i in accepted),**result})
            conditions[name]=cases
        record={'source':source,'supported':True,'controls':len(controls),'original_control_nodes':original,
                'available_unique_matches':len(np.unique(universe['mapping'][foreground[nearest[valid]]])),
                'matched_gt_nodes':len(valid),'gt_nodes':len(nodes),'baseline_foreground_pixels':len(foreground),
                'fixed_vertices':universe['count'],'fixed_edges':len(universe['weights']),
                'identity_and_monotonicity_passed':True,'conditions':conditions,'seconds':time.monotonic()-source_start}
        record['independent_prefix_distances_verified']=prefixes
        records.append(record)
        (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
        print(json.dumps({'source':source,'seconds':record['seconds'],'conditions':conditions}),flush=True)
        if index==2:
            gate=all(r.get('supported') and r['seconds']<30 and r['conditions']['ternary_route'][0]['positive_pairs']>0 for r in records)
            if not gate:
                break
    report={'scope':'Fitting-cohort counterfactual diagnostic; no adopted repair, calibration or whole-network safety claim',
            'planned_sources':len(sources),'requested_controls':args.control_count,'processed_sources':len(records),'expanded_beyond_three':len(records)>3,
            'records':records,'wall_seconds':time.monotonic()-started,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_functional_damage_pilot_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'processed_sources':len(records),'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':
    main()
