"""Fixed additive morphological closing on cached native probability maps."""

import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
from skimage.morphology import binary_closing,disk

from evaluate_adapted_native_graphs import file_hash
from run_apls_controls import graph_json
from run_native_vector_transfer import native_graph,run_metric
from run_source_graph_metrics import skeleton_adjacency


def main():
    started=time.monotonic()
    output=Path('experiments/results/2026-12-07/closing_baseline')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Closing evidence already exists')
    parent=json.loads(Path('experiments/results/2026-12-07/adapted_native_graphs/summary.json').read_text())
    assert parent['complete']
    run=Path('runs/closing_baseline').resolve()
    run.mkdir(exist_ok=True)
    records=[]
    for prior in parent['source_records']:
        if time.monotonic()-started>1800:
            break
        source=prior['source']
        cached=Path('runs/adapted_native_graphs')/source/'probability_native.npy'
        assert file_hash(cached)==prior['probability_sha256']
        probability=np.load(cached,mmap_mode='r',allow_pickle=False)
        mask=probability>=.7
        closed=np.logical_or(mask,binary_closing(mask,footprint=disk(7),mode='ignore'))
        assert not np.any(mask & ~closed)
        folder=run/source
        folder.mkdir(exist_ok=True);(folder/'debug').mkdir(exist_ok=True)
        np.save(folder/'closed_mask.npy',closed)
        raw=json.loads((Path('data/wildroad_validation/graphs_json')/(source+'.json')).read_text())
        truth=native_graph(raw)
        pixels=skeleton_adjacency(closed)
        predicted={(r*.3,c*.3):[(y*.3,x*.3) for y,x in neighbors] for (r,c),neighbors in pixels.items()}
        for name,graph in (('gt',truth),('prediction',predicted)):
            (folder/(name+'.p')).write_bytes(pickle.dumps(graph))
            (folder/(name+'.json')).write_text(json.dumps(graph_json(graph)),encoding='utf-8')
        record={'source':source,'original_positive_pixels':int(mask.sum()),'closed_positive_pixels':int(closed.sum()),
                'added_pixels':int(np.count_nonzero(closed & ~mask)),'closed_mask_sha256':file_hash(folder/'closed_mask.npy'),
                'prediction_nodes':len(predicted),'prediction_edges':sum(map(len,predicted.values()))//2}
        for kind in ('apls','topo'):
            own=prior['initialization_threshold_point7']['identity_'+kind]['value']
            assert own is not None and abs(own['mean' if kind=='apls' else 'f1']-1)<=.001
            if time.monotonic()-started+180>=1800:
                record[kind]={'skipped':'Insufficient budget for bounded metric'}
            else:
                record[kind]=run_metric(folder,folder/'gt.p',folder/'prediction.p',kind,'prediction')
        records.append(record)
        (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
        print(json.dumps(record),flush=True)
    complete=len(records)==3 and all(r.get(k,{}).get('value') is not None for r in records for k in ('apls','topo'))
    summary={'complete':complete,'radius_native_pixels':7,'radius_m':2.1,'threshold':.7,
             'scope':'Single fixed additive morphology baseline; no confidence or repair-risk guarantee; three development sources',
             'source_records':records,'wall_seconds':time.monotonic()-started,
             'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_closing_baseline_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
