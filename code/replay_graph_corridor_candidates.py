"""CPU-only replay of candidate scores and graph-corridor proxy labels."""

import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.draw import line

from evaluate_adapted_native_graphs import file_hash
from graph_corridor import GraphCorridorReference


def main():
    started=time.monotonic()
    output=Path('experiments/results/2026-12-07/graph_corridor_candidates')
    run=Path('runs/graph_corridor_candidates')
    root=Path('data/wildroad_train')
    summary=json.loads((output/'summary.json').read_text())
    assert file_hash(run/'paths.jsonl')==summary['path_cache_sha256']
    with (output/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    paths=[json.loads(line) for line in (run/'paths.jsonl').read_text().splitlines()]
    assert len(rows)==len(paths)==summary['candidate_count']
    current=None
    for row,saved in zip(rows,paths):
        assert (row['source'],int(row['tile_top']),int(row['tile_left']),int(row['pair_index']))==(
            saved['source'],saved['tile_top'],saved['tile_left'],saved['pair_index'])
        source=row['source']
        if current!=source:
            current=source
            source_info=next(s for s in summary['source_records'] if s['source']==source)
            assert file_hash(run/(source+'.npy'))==source_info['probability_sha256']
            graph_file=root/'graphs_json'/(source+'.json')
            assert file_hash(graph_file)==source_info['graph_sha256']
            reference=GraphCorridorReference(json.loads(graph_file.read_text()))
            probability=np.load(run/(source+'.npy'),allow_pickle=False)
            components,_=ndimage.label(probability>=.7,structure=np.ones((3,3)))
            with Image.open(root/'raw'/(source+'.jpg')) as image:
                width,height=image.size
            scale=np.array([height*.3/probability.shape[0],width*.3/probability.shape[1]])
        path=np.array(saved['path_grid_rc'])
        assert np.all(np.max(np.abs(np.diff(path,axis=0)),axis=1)<=1)
        first,last=components[tuple(path[0])],components[tuple(path[-1])]
        assert row['predicted_connected']==str(bool(first and first==last))
        values=probability[tuple(path.T)]
        assert abs(float(values.min())-float(row['local_bottleneck']))<1e-12
        assert abs(float(values.mean())-float(row['route_mean']))<1e-12
        assert abs(float(min(values[0],values[-1]))-float(row['endpoint_min']))<1e-12
        straight=np.array(line(*path[0],*path[-1])).T
        assert abs(float(probability[tuple(straight.T)].mean())-float(row['straight_mean']))<1e-12
        geometry=reference.evaluate(path*scale,radius=4.)
        for key,value in geometry.items():
            if isinstance(value,bool):
                assert row[key]==str(value),(source,key)
            elif value is None:
                assert row[key]=='',(source,key)
            else:
                assert abs(float(row[key])-value)<1e-8,(source,key)
    report={'replayed_candidates':len(paths),'source_count':len(summary['source_records']),
            'cached_scores_and_graph_proxy_labels_match':True,'gpu_inference_repeated':False,
            'seconds':time.monotonic()-started}
    (output/'replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
