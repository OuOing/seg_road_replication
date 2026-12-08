"""CPU replay of all frozen cohort features and nested graph proxy labels."""

import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

from evaluate_adapted_native_graphs import file_hash
from graph_corridor import GraphCorridorReference
from tolerance_candidates import FEATURES,features_and_labels


def main():
    started=time.monotonic()
    base=Path('experiments/results/2026-12-07')
    reports=[]
    for cohort in ('fit','calibration','development'):
        folder=base/('tolerance_'+cohort)
        info=json.loads((folder/'summary.json').read_text())
        assert info['complete']
        path_file=Path(info['path_cache'])
        assert file_hash(path_file)==info['path_cache_sha256']
        paths=[json.loads(line) for line in path_file.read_text().splitlines()]
        with (folder/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
            rows=list(csv.DictReader(stream))
        assert len(paths)==len(rows)==info['candidate_count']
        root=Path('data/wildroad_validation' if cohort=='development' else 'data/wildroad_train')
        run=Path('runs/graph_corridor_candidates' if cohort=='fit' else 'runs/tolerance_'+cohort)
        previous=None
        for row,saved in zip(rows,paths):
            assert (row['source'],int(row['tile_top']),int(row['tile_left']),int(row['pair_index']))==(
                saved['source'],saved['tile_top'],saved['tile_left'],saved['pair_index'])
            source=row['source']
            if previous!=source:
                previous=source
                record=next(r for r in info['records'] if r['source']==source)
                graph_file=root/'graphs_json'/(source+'.json')
                assert file_hash(graph_file)==record['graph_sha256']
                reference=GraphCorridorReference(json.loads(graph_file.read_text()))
                probability=np.load(run/(source+'.npy'),allow_pickle=False)
                h,w=record['original_hw'];gh,gw=record['grid_hw']
                assert probability.shape==(gh,gw)
                scale=np.array([h*.3/gh,w*.3/gw])
                components,_=ndimage.label(probability>=.7,structure=np.ones((3,3)))
            path=np.asarray(saved['path_grid_rc'])
            assert np.all(np.max(np.abs(np.diff(path,axis=0)),axis=1)<=1)
            recomputed=features_and_labels(probability,path,scale,reference)
            for key in FEATURES+['support4','support8']:
                assert abs(float(row[key])-recomputed[key])<1e-9,(cohort,source,key)
            for key in ('lower_label','upper_label','state','global_reachable4'):
                assert int(row[key])==recomputed[key],(cohort,source,key)
            first,last=components[tuple(path[0])],components[tuple(path[-1])]
            assert int(row['predicted_connected'])==int(bool(first and first==last))
        reports.append({'cohort':cohort,'sources':len(info['sources']),'replayed_candidates':len(rows),'matched':True})
    output=base/'tolerance_validation';output.mkdir(exist_ok=True)
    report={'cohorts':reports,'total_replayed_candidates':sum(r['replayed_candidates'] for r in reports),
            'gpu_inference_repeated':False,'seconds':time.monotonic()-started}
    (output/'replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
