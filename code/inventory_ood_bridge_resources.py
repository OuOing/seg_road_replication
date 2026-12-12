"""Bounded metadata/matching inventory, without functional-distance outcomes."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse.csgraph import connected_components
from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback
from prepare_wildroad_validation import plain_graph


def main():
    begin=time.monotonic();out=Path('experiments/results/2026-12-12/ood_bridge_inventory');out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing resource inventory')
    source=Path('experiments/results/2026-12-11/ood_holdout/summary.json');parent=json.loads(source.read_text())
    with gzip.open(source.with_name('candidates.csv.gz'),'rt',newline='') as f:rows=list(csv.DictReader(f))
    records=[]
    for record in parent['records']:
        if time.monotonic()-begin>30:raise TimeoutError('Thirty-second resource inventory budget')
        file=Path('runs/ood_holdout')/record['source']/'baseline.npz'
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['baseline_sha256']
        with np.load(file,allow_pickle=False) as z:points=z['points_rc'];edges=z['accepted_undirected_edges']
        base=weighted_graph(points,edges);_,comp=connected_components(base,directed=False);incident=base.getnnz(axis=1)>0
        pool=[r for r in rows if r['source']==record['source'] and float(r['score_max'])<=.5 and incident[int(r['first'])] and incident[int(r['last'])] and comp[int(r['first'])]!=comp[int(r['last'])]]
        pairs={tuple(sorted((int(comp[int(r['first'])]),int(comp[int(r['last'])])))) for r in pool}
        gtfile=Path('data/global_scale_ood_holdout')/f'region_{record["tile_id"]}_graph_gt.pickle'
        assert hashlib.file_digest(gtfile.open('rb'),'sha256').hexdigest()==record['gt_sha256']
        truth=clip_reference_graph(plain_graph(gtfile.read_bytes()),[64,64,1984,1984]);gt=np.asarray(truth['nodes']);original=[i for i,x in enumerate(truth['identities']) if x[0]=='node']
        augmented,_,chosen,_,_,_=node_first_edge_fallback(points,edges,gt[original]);n=len(chosen)
        records.append({'source':record['source'],'pool':len(pool),'unique_component_pairs':len(pairs),'controls':n,
                        'augmented_nodes':len(augmented),'distance_matrix_cells':n*(n+len(augmented))})
    report={'scope':'Resources only: no route distances, functional labels, fitting or outcomes used for selection',
            'source_count':len(records),'records':records,'total_candidates':sum(r['pool'] for r in records),
            'total_component_pairs':sum(r['unique_component_pairs'] for r in records),
            'original_matrix_bounds_passed':all(r['controls']<=5000 and r['distance_matrix_cells']<=40_000_000 for r in records),
            'wall_seconds':time.monotonic()-begin}
    assert len(records)==13
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
