"""Frozen graph-corridor proxy audit on connection-fit sources only."""

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import average_precision_score
from skimage.draw import line
import torch

from evaluate_adapted_native_graphs import file_hash,infer_native
from graph_corridor import GraphCorridorReference
from model import SegRoad
from path_fidelity import local_widest_shortest_path
from predicted_endpoint_benchmark import predicted_pairs


def tile_origins(length,size=512):
    if length<size:
        raise ValueError('Source smaller than fixed tile')
    return sorted(set(list(range(0,length-size+1,size))+[length-size]))


def main():
    started=time.monotonic()
    deadline=started+1200
    torch.set_num_threads(2)
    root=Path('data/wildroad_train')
    output=Path('experiments/results/2026-12-07/graph_corridor_candidates')
    output.mkdir(parents=True,exist_ok=True)
    run=Path('runs/graph_corridor_candidates')
    run.mkdir(exist_ok=True)
    if (run/'paths.jsonl').exists():
        raise FileExistsError('Existing path evidence must not be overwritten')
    info=json.loads(Path('experiments/results/2026-12-07/wildroad_finetune/summary.json').read_text())
    if info['best_epoch']==0 or info['best_selection_iou_at_point5']-info['initialization_metrics']['iou']<.005:
        raise ValueError('Domain learnability gate not passed')
    sources=sorted(json.loads((root/'source_roles.json').read_text())['connection_fit'])
    assert len(sources)==14
    checkpoint=Path('runs/wildroad_finetune/best.pt')
    assert file_hash(checkpoint)==info['best_checkpoint_sha256']
    model=SegRoad(model_size='s').to('cuda')
    model.load_state_dict(torch.load(checkpoint,map_location='cuda')['model'])
    model.eval()
    generator=np.random.default_rng(20261207)
    rows,records=[],[]
    complete=True
    with (run/'paths.jsonl').open('w',encoding='utf-8') as paths:
        for source in sources:
            if time.monotonic()>=deadline:
                complete=False
                break
            graph_file=root/'graphs_json'/(source+'.json')
            graph=json.loads(graph_file.read_text())
            reference=GraphCorridorReference(graph)
            image_file=next((root/'raw').glob(source+'.jpg'))
            with Image.open(image_file) as image:
                width,height=image.size
                probability=infer_native(model,image,deadline,return_grid=True)
            np.save(run/(source+'.npy'),probability)
            grid_h,grid_w=probability.shape
            components,_=ndimage.label(probability>=.7,structure=np.ones((3,3)))
            scale=np.array([height*.3/grid_h,width*.3/grid_w])
            source_rows=[]
            interrupted=False
            for top in tile_origins(grid_h):
                if interrupted:
                    break
                for left in tile_origins(grid_w):
                    tile=probability[top:top+512,left:left+512]
                    pairs=predicted_pairs(tile,generator,maximum=16)
                    for index,(start,end) in enumerate(pairs):
                        if time.monotonic()>=deadline:
                            complete=False
                            interrupted=True
                            break
                        route,score,_=local_widest_shortest_path(tile,start,end)
                        global_route=route+[top,left]
                        physical=global_route*scale
                        truth=reference.evaluate(physical,radius=4.)
                        straight=np.array(line(*start,*end)).T
                        first=components[tuple(np.array(start)+[top,left])]
                        last=components[tuple(np.array(end)+[top,left])]
                        row={'source':source,'tile_top':top,'tile_left':left,'pair_index':index,
                             'predicted_connected':bool(first and first==last),
                             'endpoint_min':min(float(tile[start]),float(tile[end])),
                             'straight_mean':float(tile[tuple(straight.T)].mean()),'local_bottleneck':score,
                             'route_mean':float(tile[tuple(route.T)].mean()),**truth}
                        rows.append(row);source_rows.append(row)
                        paths.write(json.dumps({'source':source,'tile_top':top,'tile_left':left,'pair_index':index,
                                                'path_grid_rc':global_route.tolist()})+'\n')
                    if interrupted:
                        break
            records.append({'source':source,'candidates':len(source_rows),'fully_processed':not interrupted,
                            'global_reachable':sum(r['global_reachable'] for r in source_rows),
                            'corridor_feasible':sum(r['corridor_feasible'] for r in source_rows),
                            'graph_supported_proxy':sum(r['graph_supported_proxy'] for r in source_rows),
                            'image_sha256':file_hash(image_file),'graph_sha256':file_hash(graph_file),
                            'probability_sha256':file_hash(run/(source+'.npy'))})
            (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
            print(json.dumps(records[-1]),flush=True)
    with (output/'per_candidate.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=list(rows[0]) if rows else ['source']
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    targets={}
    for name in ('global_reachable','corridor_feasible','graph_supported_proxy'):
        labels=np.array([r[name] for r in rows])
        targets[name]={'positive':int(labels.sum()),'total':len(rows),
                       'average_precision':{s:float(average_precision_score(labels,[r[s] for r in rows]))
                                            for s in ('endpoint_min','straight_mean','local_bottleneck','route_mean')}
                                            if len(np.unique(labels))==2 else None}
    summary={'complete':complete and len(records)==len(sources),'processed_sources':len(records),'planned_sources':len(sources),
             'scope':'Connection-fit development sources; graph-corridor proxy, not exact route truth, calibration or repair',
             'radius_m':4.,'geometry_support_cutoff':.9,'model_sha256':info['best_checkpoint_sha256'],
             'candidate_count':len(rows),'targets':targets,'source_records':records,
             'predicted_disconnected_count':sum(not r['predicted_connected'] for r in rows),
             'proxy_positive_and_predicted_disconnected':sum(r['graph_supported_proxy'] and not r['predicted_connected'] for r in rows),
             'global_reachable_but_corridor_infeasible':sum(r['global_reachable'] and not r['corridor_feasible'] for r in rows),
             'support90_but_corridor_infeasible':sum(r['geometry_support_fraction']>=.9 and not r['corridor_feasible'] for r in rows),
             'path_cache_sha256':file_hash(run/'paths.jsonl'),
             'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_graph_corridor_audit_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
             'wall_seconds':time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_records'}),flush=True)


if __name__=='__main__':
    main()
