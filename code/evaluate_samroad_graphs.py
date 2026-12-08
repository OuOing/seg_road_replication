"""CPU evaluation of frozen full-image SAM-Road development graphs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.metrics import average_precision_score

from clip_reference_graph import clip_reference_graph
from graph_corridor import GraphCorridorReference
from prepare_wildroad_validation import plain_graph
from run_apls_controls import graph_json
from run_native_vector_transfer import run_metric


def adjacency(graph):
    points=[tuple(map(float,p)) for p in graph['nodes']]
    if len(set(points))!=len(points):raise ValueError('Serializer would merge distinct coordinate-coincident nodes')
    result={point:[] for point in points}
    for a,b in graph['edges']:
        result[points[a]].append(points[b]);result[points[b]].append(points[a])
    return result


def main():
    start=time.monotonic();root=Path('runs/samroad_full');out=Path('experiments/results/2026-12-08/samroad_evaluation')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Frozen evaluation exists')
    controls=json.loads(Path('experiments/results/2026-12-07/apls_controls/summary.json').read_text())
    assert hashlib.file_digest(Path('runs/toolchains/apls.exe').open('rb'),'sha256').hexdigest()==controls['binary_sha256']
    topo=json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())
    for name,sha in topo['source_sha256'].items():
        assert hashlib.file_digest((Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo')/name).open('rb'),'sha256').hexdigest()==sha
    records=[]
    for number in (2500,2501,2502):
        if time.monotonic()-start>900:break
        original=plain_graph(Path(f'data/global_scale_pilot/region_{number}_graph_gt.pickle').read_bytes())
        truth=clip_reference_graph(original,(64,64,1984,1984))
        prediction=json.loads((root/str(number)/'prediction.json').read_text())
        folder=(Path('runs/samroad_evaluation')/str(number)).resolve();folder.mkdir(parents=True,exist_ok=True);(folder/'debug').mkdir(exist_ok=True)
        (folder/'reference_clipped.json').write_text(json.dumps(truth))
        for name,graph in (('gt',truth),('prediction',prediction)):
            graph=adjacency(graph)
            (folder/(name+'.p')).write_bytes(pickle.dumps(graph))
            (folder/(name+'.json')).write_text(json.dumps(graph_json(graph)))
        record={'source':number,'original_gt_nodes':len(original['nodes']),'clipped_gt_nodes':len(truth['nodes']),
                'clipped_gt_edges':len(truth['edges']),'predicted_nodes':len(prediction['nodes']),'predicted_edges':len(prediction['edges']),
                'gt_components':len(set(GraphCorridorReference(truth,scale=1).components.values()))}
        for kind in ('apls','topo'):
            if time.monotonic()-start>720:record[kind]={'skipped':'Overall budget'};continue
            identity=run_metric(folder,folder/'gt.p',folder/'gt.p',kind,'identity')
            record['identity_'+kind]=identity
            key='mean' if kind=='apls' else 'f1'
            if identity['value'] is not None and abs(identity['value'][key]-1)<=.001:
                record[kind]=run_metric(folder,folder/'gt.p',folder/'prediction.p',kind,'prediction')
            else:record[kind]={'skipped':'Native-reference identity control did not meet 1e-3 tolerance'}
        cache=np.load(root/str(number)/'prediction.npz',allow_pickle=False)
        points=cache['points_rc'];groups={}
        for edge,score in zip(cache['query_edges'],cache['edge_scores']):
            a,b=sorted(map(int,edge));groups[(a,b)]=max(groups.get((a,b),0.),float(score))
        candidates=sorted(groups)
        if len(candidates)>5000:
            candidates=sorted(candidates,key=lambda pair:hashlib.sha256(f'{number}:{pair}'.encode()).hexdigest())[:3000]
        reference=GraphCorridorReference(truth,scale=1);rows=[];begin=time.monotonic()
        for i,(a,b) in enumerate(candidates):
            if time.monotonic()-start>900:break
            endpoints=points[[a,b]];steps=max(2,int(np.ceil(np.linalg.norm(endpoints[1]-endpoints[0])))+1)
            path=np.linspace(endpoints[0],endpoints[1],steps)
            labels=[reference.evaluate(path,radius=r) for r in (4.,8.)]
            assert not labels[0]['graph_supported_proxy'] or labels[1]['graph_supported_proxy']
            row={'source':number,'first':a,'last':b,'score_max':groups[(a,b)],'length_m':float(np.linalg.norm(endpoints[1]-endpoints[0])),
                 'accepted':groups[(a,b)]>.5}
            for radius,result in zip((4,8),labels):
                for key in ('start_matched','end_matched','global_reachable','geometry_support_fraction','corridor_feasible','graph_supported_proxy'):
                    row[f'{key}_{radius}m']=result[key]
            rows.append(row)
            if i==99 and (time.monotonic()-begin)/100>.1:break
        with (out/f'{number}_candidates.csv').open('w',newline='',encoding='utf-8') as stream:
            if rows:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        record.update(all_unique_queries=len(groups),planned_labels=len(candidates),labeled_queries=len(rows),label_seconds=time.monotonic()-begin)
        for radius in (4,8):
            y=[r[f'graph_supported_proxy_{radius}m'] for r in rows];accepted=[r for r in rows if r['accepted']]
            record[f'proxy_{radius}m']={'positive':sum(y),'negative':len(y)-sum(y),'accepted':len(accepted),
                                      'accepted_negative':sum(not r[f'graph_supported_proxy_{radius}m'] for r in accepted),
                                      'ap':float(average_precision_score(y,[r['score_max'] for r in rows])) if any(y) else None}
        records.append(record);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
    (out/'summary.json').write_text(json.dumps({'scope':'Frozen three-image development-only graph and corridor diagnostics',
              'records':records,'wall_seconds':time.monotonic()-start,'apls_controls_sha256':controls['binary_sha256']},indent=2))


if __name__=='__main__':main()
