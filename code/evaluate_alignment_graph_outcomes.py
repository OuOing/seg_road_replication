"""Identity-gated graph outcomes on fixed nodes and frozen connection scores."""
from collections import defaultdict
import gzip
import csv
import hashlib
import json
from pathlib import Path
import pickle
import time

import networkx as nx
import numpy as np

from clip_reference_graph import clip_reference_graph
from evaluate_samroad_graphs import adjacency
from run_apls_controls import graph_json
from run_native_vector_transfer import run_metric


CONDITIONS=('baseline_05','native_05','native_same_k','geometry_same_k')


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/alignment_graph_outcomes');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Do not overwrite graph outcome evidence')
    controls=json.loads(Path('experiments/results/2026-12-07/apls_controls/summary.json').read_text())
    assert hashlib.file_digest(Path('runs/toolchains/apls.exe').open('rb'),'sha256').hexdigest()==controls['binary_sha256']
    topo=json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())
    for name,sha in topo['source_sha256'].items():assert hashlib.file_digest((Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo')/name).open('rb'),'sha256').hexdigest()==sha
    frozen=json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())
    file=Path('experiments/results/2026-12-08/alignment_comparison/predictions.csv.gz')
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    by_source=defaultdict(list)
    for r in rows:by_source[r['source']].append(r)
    assert len(rows)==18392 and set(by_source)=={r['source'] for r in frozen['records']}
    records=[];reason='complete'
    for index,record in enumerate(frozen['records']):
        if time.monotonic()-start>=600:reason='budget';break
        begin=time.monotonic();source=record['source'];current=by_source[source]
        folder=(Path('runs/alignment_graph_outcomes')/source).resolve();folder.mkdir(parents=True,exist_ok=True);(folder/'debug').mkdir(exist_ok=True)
        cache=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(cache.open('rb'),'sha256').hexdigest()==record['cache_sha256']
        with np.load(cache,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);original_edges=bundle['accepted_undirected_edges']
        key=lambda r:(int(r['first']),int(r['last']))
        baseline=[key(r) for r in current if float(r['baseline'])>.5];assert set(baseline)==set(map(tuple,original_edges))
        k=len(baseline)
        choose=lambda name:[key(r) for r in sorted(current,key=lambda r:(-float(r[name]),*key(r)))[:k]]
        selected={'baseline_05':baseline,'native_05':[key(r) for r in current if float(r['native_path'])>.5],
                  'native_same_k':choose('native_path'),'geometry_same_k':choose('matched_geometry')}
        scale=np.asarray(record['actual_gsd_yx']);gh,gw=record['model_hw'];raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist()
        truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]])
        graphs={'gt':truth,**{name:{'nodes':points.tolist(),'edges':edges} for name,edges in selected.items()}}
        result={'source':source,'nodes':len(points),'k':k,'gt_nodes':len(truth['nodes']),'gt_edges':len(truth['edges']),'conditions':{}}
        try:
            for name,graph in graphs.items():
                adj=adjacency(graph);(folder/(name+'.p')).write_bytes(pickle.dumps(adj));(folder/(name+'.json')).write_text(json.dumps(graph_json(adj)))
            for name,edges in selected.items():
                graph=nx.Graph();graph.add_nodes_from(range(len(points)));graph.add_edges_from(edges)
                result['conditions'][name]={'edges':len(edges),'components_including_isolates':nx.number_connected_components(graph),
                    'edge_length_m':float(sum(np.linalg.norm(points[a]-points[b]) for a,b in edges))}
            for kind in ('apls','topo'):
                if time.monotonic()-start>=600:result['identity_'+kind]={'skipped':'Overall launch budget'};continue
                identity=run_metric(folder,folder/'gt.p',folder/'gt.p',kind,'identity');result['identity_'+kind]=identity
                field='mean' if kind=='apls' else 'f1';passed=identity['value'] is not None and abs(identity['value'][field]-1)<=.001
                for name in CONDITIONS:
                    if not passed:result['conditions'][name][kind]={'skipped':'Reference identity gate failed'}
                    elif time.monotonic()-start>=600:result['conditions'][name][kind]={'skipped':'Overall launch budget'}
                    else:result['conditions'][name][kind]=run_metric(folder,folder/'gt.p',folder/(name+'.p'),kind,name)
        except ValueError as error:result['serialization_error']=str(error)
        result['seconds']=time.monotonic()-begin;records.append(result);(out/'progress.json').write_text(json.dumps({'records':records},indent=2))
        print(json.dumps({'source':source,'seconds':result['seconds'],'conditions':result['conditions'],'serialization_error':result.get('serialization_error')}),flush=True)
        if index==2:
            passed=all('serialization_error' not in r and r['seconds']<90 and all(r.get('identity_'+kind,{}).get('value') is not None and abs(r['identity_'+kind]['value']['mean' if kind=='apls' else 'f1']-1)<=.001 for kind in ('apls','topo')) for r in records)
            if not passed:reason='three_source_gate';break
    aggregate={}
    for kind,field in (('apls','mean'),('topo','f1')):
        complete=len(records)==14 and all(r['conditions'].get(name,{}).get(kind,{}).get('value') is not None for r in records for name in CONDITIONS)
        entry={'all_four_conditions_defined_sources':sum(all(r['conditions'].get(name,{}).get(kind,{}).get('value') is not None for name in CONDITIONS) for r in records),'full_fourteen_mean_reported':complete}
        if complete:
            entry['macro']={name:float(np.mean([r['conditions'][name][kind]['value'][field] for r in records])) for name in CONDITIONS}
            entry['source_deltas']={name:[{'source':r['source'],'delta':r['conditions'][name][kind]['value'][field]-r['conditions']['baseline_05'][kind]['value'][field]} for r in records] for name in CONDITIONS if name!='baseline_05'}
        aggregate[kind]=entry
    report={'scope':'Post-development fixed-candidate graph outcomes, not independent testing','records':records,'aggregate':aggregate,'stop_reason':reason,
            'apls_binary_sha256':controls['binary_sha256'],'scores_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_alignment_graph_outcomes_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'wall_seconds':time.monotonic()-start}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'aggregate':aggregate,'stop_reason':reason,'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()
