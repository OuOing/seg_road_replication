"""Recompute all effects without imagery, model weights or dense probability caches."""
import argparse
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
from functional_graph_diagnostics import selected_distances
from single_bridge_effects import cross_bridge_effect


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gt-root',type=Path,default=Path('data/wildroad_train/graphs_json'));args=parser.parse_args()
    start=time.monotonic();root=Path('experiments/results/2026-12-11');folder=root/'lightweight_replay';manifest=json.loads((folder/'manifest.json').read_text())
    for name,entry in manifest['files'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==entry['sha256']
    with gzip.open(folder/'predicted_graphs.json.gz','rt',encoding='utf-8') as stream:bundle=json.load(stream)
    tables={}
    for name in ('single_bridge','single_bridge_roleout'):
        file=root/name/'candidates.csv.gz';assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest['input_tables_sha256'][name]
        with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream):tables.setdefault(row['source'],[]).append(row)
    counts=[]
    for source,record in bundle['sources'].items():
        gt_file=args.gt_root/(source+'.json')
        if not gt_file.exists():raise FileNotFoundError(f'Original GT is required: {gt_file}; no favorable fallback is defined')
        assert hashlib.sha256(gt_file.read_bytes()).hexdigest()==record['gt_json_sha256']
        raw=json.loads(gt_file.read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist();truth=clip_reference_graph(raw,record['covered_bounds_rc_m']);gt=np.asarray(truth['nodes'])
        original=np.asarray([i for i,v in enumerate(truth['identities']) if v[0]=='node']);points,edges,ids,matched,offsets,_=node_first_edge_fallback(np.asarray(record['points_rc_m']),record['edges'],gt[original]);controls=original[ids]
        graph=weighted_graph(points,edges);_,component=connected_components(graph,directed=False);reference=selected_distances(weighted_graph(gt,truth['edges']),controls)
        distance=np.concatenate([dijkstra(graph,directed=False,indices=matched[i:i+32]) for i in range(0,len(matched),32)])
        for row in tables[source]:
            a,b=int(row['first']),int(row['last']);left=np.flatnonzero(component[matched]==component[a]);right=np.flatnonzero(component[matched]==component[b]);assert component[a]!=component[b]
            after=distance[left,a,None]+np.linalg.norm(points[a]-points[b])+distance[right,b][None,:]+offsets[left,None]+offsets[right][None,:]
            replay=cross_bridge_effect(reference[np.ix_(left,right)],after)
            assert replay['observable']==(row['observable']=='True')
            for key in ('observed_pairs','recovered_positive_pairs','new_false_reachable_pairs'):assert replay[key]==int(row[key]),(source,a,b,key)
            for key in ('maximum_shortening_loss','positive_pair_error_reduction_sum'):assert np.isclose(replay[key],float(row[key]),atol=1e-8,rtol=1e-10),(source,a,b,key)
        counts.append({'source':source,'candidate_replays':len(tables[source])})
    assert len(counts)==25 and sum(r['candidate_replays'] for r in counts)==3546
    report={'scope':'All 3546 frozen marginal effects replayed from lightweight predicted graphs and original GT; no image/checkpoint/cuda/dense probability cache loaded',
        'records':counts,'all_passed':True,'wall_seconds':time.monotonic()-start}
    (folder/'replay_verified.json').write_text(json.dumps(report,indent=2));print(json.dumps({'all_passed':True,'sources':25,'candidates':3546,'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()
