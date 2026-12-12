"""Rebuild real added graphs on 65 nonempty, outcome-unselected OOD bridges."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse.csgraph import connected_components,dijkstra
from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback
from prepare_wildroad_validation import plain_graph
from single_bridge_effects import cross_bridge_effect


def main():
    begin=time.monotonic();root=Path('experiments/results/2026-12-12/ood_bridge_grouped');out=root/'nonempty_dijkstra_validation.json'
    if out.exists():raise FileExistsError('Existing actual-graph validation')
    summary=json.loads((root/'summary.json').read_text())
    with gzip.open(root/'candidates.csv.gz','rt',newline='') as f:rows=list(csv.DictReader(f))
    records=[]
    def budget():
        if time.monotonic()-begin>30:raise TimeoutError('Thirty-second nonempty Dijkstra budget')
    for record in summary['records']:
        budget();source=record['source'];current=sorted([r for r in rows if r['source']==source],key=lambda r:(int(r['first']),int(r['last'])))
        designated=current[:5];selected=[r for r in current if r['observable']=='True'][:5];assert len(selected)==5
        file=Path('runs/ood_holdout')/source/'baseline.npz';assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['baseline_sha256']
        with np.load(file,allow_pickle=False) as z:points=z['points_rc'];edges=z['accepted_undirected_edges']
        gtfile=Path('data/global_scale_ood_holdout')/f'region_{source[4:]}_graph_gt.pickle';assert hashlib.file_digest(gtfile.open('rb'),'sha256').hexdigest()==record['gt_sha256']
        truth=clip_reference_graph(plain_graph(gtfile.read_bytes()),[64,64,1984,1984]);gt=np.asarray(truth['nodes']);tg=weighted_graph(gt,truth['edges']);original=np.asarray([i for i,x in enumerate(truth['identities']) if x[0]=='node'],dtype=int)
        points,edges,chosen,matched,offsets,_=node_first_edge_fallback(points,edges,gt[original]);controls=original[chosen]
        assert controls.tolist()==record['matching']['gt_clipped_ids'] and matched.tolist()==record['matching']['predicted_ids']
        assert np.array_equal(offsets,record['matching']['offsets_m'])
        base=weighted_graph(points,edges);_,comp=connected_components(base,directed=False);maximum=0.;ids=[]
        for row in selected:
            budget();a,b=int(row['first']),int(row['last'])
            if comp[a]>comp[b]:a,b=b,a
            left=np.flatnonzero(comp[matched]==comp[a]);right=np.flatnonzero(comp[matched]==comp[b]);assert len(left)>0 and len(right)>0
            assert len(left)==int(row['left_controls']) and len(right)==int(row['right_controls'])
            end_a=dijkstra(base,directed=False,indices=a)[matched[left]];end_b=dijkstra(base,directed=False,indices=b)[matched[right]]
            expected=end_a[:,None]+np.linalg.norm(points[a]-points[b])+end_b[None,:]+offsets[left,None]+offsets[right][None,:]
            edited=weighted_graph(points,[*edges,(a,b)]);actual=np.empty_like(expected);reference=np.empty_like(expected)
            for first in range(0,len(left),32):
                budget();ls=left[first:first+32]
                actual[first:first+32]=dijkstra(edited,directed=False,indices=matched[ls])[:,matched[right]]+offsets[ls,None]+offsets[right][None,:]
                reference[first:first+32]=dijkstra(tg,directed=False,indices=controls[ls])[:,controls[right]]
            assert np.allclose(actual,expected,atol=1e-8,rtol=1e-10)
            maximum=max(maximum,float(np.max(np.abs(actual-expected))))
            effects=cross_bridge_effect(reference,actual)
            for key,value in effects.items():
                if key=='observable':assert value is True
                elif isinstance(value,int):assert value==int(row[key])
                else:assert np.isclose(value,float(row[key]),atol=1e-8,rtol=1e-10)
            functional=int(effects['recovered_positive_pairs']>0 and effects['new_false_reachable_pairs']==0 and effects['maximum_shortening_loss']<=1e-8)
            assert functional==int(row['functional']);ids.append([int(row['first']),int(row['last'])])
        records.append({'source':source,'original_designated_checks':len(designated),'original_designated_nonempty':sum(r['observable']=='True' for r in designated),'additional_nonempty_checks':len(selected),'node_pairs':ids,'maximum_absolute_distance_error':maximum})
    report={'all_passed':True,'sources':len(records),'original_designated':sum(r['original_designated_checks'] for r in records),
        'original_designated_nonempty':sum(r['original_designated_nonempty'] for r in records),
        'additional_nonempty_checks':sum(r['additional_nonempty_checks'] for r in records),'records':records,
        'scope':'First five observable candidates per source, selected without effect/path/score outcomes; all cross-control pairs; not all candidates',
        'maximum_absolute_distance_error':max(r['maximum_absolute_distance_error'] for r in records),'wall_seconds':time.monotonic()-begin}
    budget();out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='records'}))


if __name__=='__main__':main()
