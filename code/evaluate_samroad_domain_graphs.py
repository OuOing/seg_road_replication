"""Identity-gated paired graph metrics for fixed domain-adapted SAM-Road."""
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np

from clip_reference_graph import clip_reference_graph
from evaluate_samroad_graphs import adjacency
from run_apls_controls import graph_json
from run_native_vector_transfer import run_metric


def main():
    started=time.monotonic();out=Path('experiments/results/2026-12-08/samroad_domain_graphs')
    if (out/'metrics.json').exists():raise FileExistsError('Paired metric evidence exists')
    inference=json.loads((out/'inference.json').read_text());lookup={(r['source'],r['condition']):r for r in inference['records']}
    controls=json.loads(Path('experiments/results/2026-12-07/apls_controls/summary.json').read_text())
    assert hashlib.file_digest(Path('runs/toolchains/apls.exe').open('rb'),'sha256').hexdigest()==controls['binary_sha256']
    topo=json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())
    for name,sha in topo['source_sha256'].items():
        assert hashlib.file_digest((Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo')/name).open('rb'),'sha256').hexdigest()==sha
    records=[]
    for source in ('data154','data155','data156'):
        if (source,'adapted') not in lookup or time.monotonic()-started>720:break
        initial=lookup[(source,'initial')];assert initial['covered_rectangle_meters']==lookup[(source,'adapted')]['covered_rectangle_meters']
        raw=json.loads(Path(f'data/wildroad_validation/graphs_json/{source}.json').read_text());meters={**raw,'nodes':(np.array(raw['nodes'])*.3).tolist()}
        truth=clip_reference_graph(meters,initial['covered_rectangle_meters'])
        folder=(Path('runs/samroad_domain_metrics')/source).resolve();folder.mkdir(parents=True,exist_ok=True);(folder/'debug').mkdir(exist_ok=True)
        (folder/'reference_clipped.json').write_text(json.dumps(truth))
        graphs={'gt':truth}
        for condition in ('initial','adapted'):graphs[condition]=json.loads(Path(f'runs/samroad_domain_graphs/{source}/{condition}/prediction_meters.json').read_text())
        for condition,graph in graphs.items():
            graph=adjacency(graph);(folder/(condition+'.p')).write_bytes(pickle.dumps(graph));(folder/(condition+'.json')).write_text(json.dumps(graph_json(graph)))
        record={'source':source,'clipped_gt_nodes':len(truth['nodes']),'clipped_gt_edges':len(truth['edges']),'conditions':{}}
        for kind in ('apls','topo'):
            if time.monotonic()-started>720:record['identity_'+kind]={'skipped':'Overall fifteen-minute budget'};continue
            identity=run_metric(folder,folder/'gt.p',folder/'gt.p',kind,'identity');record['identity_'+kind]=identity
            key='mean' if kind=='apls' else 'f1'
            for condition in ('initial','adapted'):
                record['conditions'].setdefault(condition,{})
                if identity['value'] is not None and abs(identity['value'][key]-1)<=.001:
                    record['conditions'][condition][kind]=run_metric(folder,folder/'gt.p',folder/(condition+'.p'),kind,condition)
                else:record['conditions'][condition][kind]={'skipped':'Native-reference self control did not meet 1e-3 tolerance'}
        records.append(record);(out/'metrics_progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
    (out/'metrics.json').write_text(json.dumps({'scope':'Paired initial/adapted graph metrics on previously viewed development sources; no repair/calibration',
                    'records':records,'apls_binary_sha256':controls['binary_sha256'],'wall_seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':main()
