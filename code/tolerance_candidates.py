"""Frozen candidate features and nested corridor proxies across source cohorts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.draw import line
import torch

from audit_graph_corridor_candidates import tile_origins
from evaluate_adapted_native_graphs import file_hash,infer_native
from graph_corridor import GraphCorridorReference
from model import SegRoad
from path_fidelity import local_widest_shortest_path
from predicted_endpoint_benchmark import predicted_pairs


FEATURES=['endpoint_min','endpoint_distance_m','straight_mean','local_bottleneck','route_mean','route_length_ratio']


def tolerance_state(lower,upper):
    if lower not in (0,1,False,True) or upper not in (0,1,False,True) or lower>upper:
        raise ValueError('Nested binary proxy labels required')
    return 2 if lower else int(bool(upper))


def features_and_labels(probability,path,scale,reference):
    path=np.asarray(path,dtype=int)
    physical=path*np.asarray(scale)
    distance=float(np.linalg.norm(physical[-1]-physical[0]))
    if distance<=0:
        raise ValueError('Distinct endpoints required')
    scores=probability[tuple(path.T)]
    straight=np.array(line(*path[0],*path[-1])).T
    lower=reference.evaluate(physical,radius=4.)
    upper=reference.evaluate(physical,radius=8.)
    y4,y8=int(lower['graph_supported_proxy']),int(upper['graph_supported_proxy'])
    return {'endpoint_min':float(min(scores[0],scores[-1])),'endpoint_distance_m':distance,
            'straight_mean':float(probability[tuple(straight.T)].mean()),'local_bottleneck':float(scores.min()),
            'route_mean':float(scores.mean()),'route_length_ratio':lower['proposed_length_m']/distance,
            'lower_label':y4,'upper_label':y8,'state':tolerance_state(y4,y8),
            'support4':lower['geometry_support_fraction'],'support8':upper['geometry_support_fraction'],
            'global_reachable4':int(lower['global_reachable'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('fit','calibration','development'),required=True)
    args=parser.parse_args()
    started=time.monotonic()
    torch.set_num_threads(2)
    output=Path('experiments/results/2026-12-07')/('tolerance_'+args.cohort)
    run=Path('runs')/('tolerance_'+args.cohort)
    output.mkdir(parents=True,exist_ok=True);run.mkdir(exist_ok=True)
    if (output/'summary.json').exists() or (run/'paths.jsonl').exists():
        raise FileExistsError('Existing cohort evidence must not be overwritten')
    training=json.loads(Path('experiments/results/2026-12-07/wildroad_finetune/summary.json').read_text())
    expected_model=training['best_checkpoint_sha256']
    checkpoint=Path('runs/wildroad_finetune/best.pt')
    assert file_hash(checkpoint)==expected_model
    root=Path('data/wildroad_validation' if args.cohort=='development' else 'data/wildroad_train')
    roles=json.loads(Path('data/wildroad_train/source_roles.json').read_text())
    if args.cohort=='development':
        sources=sorted(s['source'] for s in json.loads((root/'manifest.json').read_text())['sources'])
    else:
        sources=sorted(roles['connection_fit' if args.cohort=='fit' else 'connection_calibration'])
    assert len(sources)=={'fit':14,'calibration':11,'development':33}[args.cohort]
    old_rows,old_paths=None,None
    model=None
    if args.cohort=='fit':
        with Path('experiments/results/2026-12-07/graph_corridor_candidates/per_candidate.csv').open(newline='',encoding='utf-8') as stream:
            old_rows=list(csv.DictReader(stream))
        path_file=Path('runs/graph_corridor_candidates/paths.jsonl')
        old_summary=json.loads(Path('experiments/results/2026-12-07/graph_corridor_candidates/summary.json').read_text())
        assert file_hash(path_file)==old_summary['path_cache_sha256']
        old_paths=[json.loads(s) for s in path_file.read_text().splitlines()]
        assert len(old_rows)==len(old_paths)==2636
    else:
        path_file=run/'paths.jsonl'
        model=SegRoad(model_size='s').to('cuda')
        model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model']);model.eval()
    generator=np.random.default_rng(20261208)
    rows,records=[],[]
    stream=path_file.open('a',encoding='utf-8') if args.cohort!='fit' else None
    try:
        for source in sources:
            if time.monotonic()-started>=1200:
                raise TimeoutError('Twenty-minute cohort budget reached; incomplete progress retained')
            graph_file=root/'graphs_json'/(source+'.json')
            reference=GraphCorridorReference(json.loads(graph_file.read_text()))
            image_file=root/'raw'/(source+'.jpg')
            with Image.open(image_file) as image:
                width,height=image.size
                if args.cohort=='fit':
                    probability=np.load(Path('runs/graph_corridor_candidates')/(source+'.npy'),allow_pickle=False)
                else:
                    probability=infer_native(model,image,started+1200,return_grid=True)
                    np.save(run/(source+'.npy'),probability)
            h,w=probability.shape
            scale=np.array([height*.3/h,width*.3/w])
            components,_=ndimage.label(probability>=.7,structure=np.ones((3,3)))
            candidates=[]
            if args.cohort=='fit':
                for old,saved in zip(old_rows,old_paths):
                    if old['source']==source:
                        candidates.append((int(old['tile_top']),int(old['tile_left']),int(old['pair_index']),np.array(saved['path_grid_rc']),old))
            else:
                for top in tile_origins(h):
                    for left in tile_origins(w):
                        tile=probability[top:top+512,left:left+512]
                        for index,(first,last) in enumerate(predicted_pairs(tile,generator,maximum=16)):
                            path,_,_=local_widest_shortest_path(tile,first,last)
                            candidates.append((top,left,index,path+[top,left],None))
            source_rows=[]
            for top,left,index,path,old in candidates:
                if time.monotonic()-started>=1200:
                    raise TimeoutError('Cohort label budget reached; incomplete progress retained')
                first,last=components[tuple(path[0])],components[tuple(path[-1])]
                row={'source':source,'tile_top':top,'tile_left':left,'pair_index':index,
                     'predicted_connected':int(bool(first and first==last)),**features_and_labels(probability,path,scale,reference)}
                if old is not None:
                    assert row['lower_label']==int(old['graph_supported_proxy']=='True')
                    for feature in ('endpoint_min','straight_mean','local_bottleneck','route_mean'):
                        assert abs(row[feature]-float(old[feature]))<1e-10
                else:
                    stream.write(json.dumps({'source':source,'tile_top':top,'tile_left':left,'pair_index':index,
                                             'path_grid_rc':path.tolist()})+'\n')
                rows.append(row);source_rows.append(row)
            records.append({'source':source,'candidates':len(source_rows),'states':[sum(r['state']==s for r in source_rows) for s in range(3)],
                            'image_sha256':file_hash(image_file),'graph_sha256':file_hash(graph_file),
                            'grid_hw':[h,w],'original_hw':[height,width]})
            (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
            print(json.dumps(records[-1]),flush=True)
    finally:
        if stream is not None:
            stream.close()
    with (output/'per_candidate.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['source'])
        writer.writeheader();writer.writerows(rows)
    summary={'complete':True,'cohort':args.cohort,'sources':sources,'records':records,'candidate_count':len(rows),
             'state_counts':[sum(r['state']==s for r in rows) for s in range(3)],'features':FEATURES,
             'model_sha256':expected_model,'path_cache':path_file.as_posix(),'path_cache_sha256':file_hash(path_file),
             'scope':'Nested four/eight-meter graph proxies; not verified real-world labels or calibrated probability bounds',
             'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_tolerance_learning_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
             'wall_seconds':time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)


if __name__=='__main__':
    main()
