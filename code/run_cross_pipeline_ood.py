"""Post-hoc fixed two-pipeline additions on the already viewed 13 OOD tiles."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.special import softmax
from skimage.draw import line

from audit_graph_corridor_candidates import tile_origins
from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from component_damage_audit import ConnectivityDamageCounter
from edge_projection_controls import node_first_edge_fallback
from functional_graph_diagnostics import (pixel_edge_universe, distances,
    selected_distances, endpoint_attached_distances, functional_losses)
from graph_corridor import GraphCorridorReference
from path_fidelity import local_widest_shortest_path
from predicted_endpoint_benchmark import predicted_pairs
from prepare_wildroad_validation import plain_graph
from tolerance_candidates import FEATURES

OUT = Path('experiments/results/2026-12-12/cross_pipeline_ood_typed')
RUN = Path('runs/cross_pipeline_ood_typed')
PLAN = Path('experiments/2026-12-12_cross_pipeline_ood_plan.md')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def features(probability, path, scale):
    path = np.asarray(path, dtype=int)
    physical = path * np.asarray(scale)
    distance = float(np.linalg.norm(physical[-1] - physical[0]))
    if distance <= 0:
        raise ValueError('Distinct candidate endpoints required')
    values = probability[tuple(path.T)]
    straight = np.array(line(*path[0], *path[-1])).T
    return dict(zip(FEATURES, [float(min(values[0], values[-1])), distance,
        float(probability[tuple(straight.T)].mean()), float(values.min()),
        float(values.mean()), float(np.linalg.norm(np.diff(physical, axis=0), axis=1).sum()) / distance]))


def scores(rows, parameters):
    if not rows:
        return np.empty(0)
    X = np.array([[r[f] for f in FEATURES] for r in rows], dtype=float)
    standardized = (X - parameters['mean']) / parameters['scale']
    result = softmax(standardized @ np.array(parameters['coefficient']).T + parameters['intercept'], axis=1)
    return result[:, parameters['classes'].index(2)]


def preflight(parameters):
    import joblib
    folder = Path('experiments/results/2026-12-07/tolerance_fit')
    with (folder/'per_candidate.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))[:12]
    with Path('runs/graph_corridor_candidates/paths.jsonl').open(encoding='utf-8') as f:
        paths = [json.loads(next(f)) for _ in range(12)]
    info = {r['source']:r for r in read(folder/'summary.json')['records']}
    maximum = 0.
    for row, path in zip(rows, paths):
        assert row['source'] == path['source']
        p = np.load('runs/graph_corridor_candidates/'+row['source']+'.npy', allow_pickle=False)
        meta = info[row['source']]
        scale = np.array(meta['original_hw']) * .3 / np.array(meta['grid_hw'])
        actual = features(p, path['path_grid_rc'], scale)
        maximum = max(maximum, max(abs(actual[f]-float(row[f])) for f in FEATURES))
    assert maximum < 1e-12
    model_file = Path(parameters['path'])
    assert sha(model_file) == parameters['sha256']
    model = joblib.load(model_file)
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    error = float(np.max(np.abs(scores(rows, parameters)-model.predict_proba(X)[:,list(model.classes_).index(2)])))
    assert error < 1e-12
    return {'old_candidate_feature_rows':12, 'maximum_feature_error':maximum,
            'maximum_numeric_model_error':error, 'old_gt_labels_recomputed':False}


def predict(protocol, parameters, started):
    import os
    import torch
    from model import SegRoad
    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(Path('data/global_scale_ood_holdout').resolve()) and not p.name.endswith('_sat.png'):
                raise PermissionError('Prediction phase cannot read OOD GT')
    sys.addaudithook(guard)
    save(OUT/'preflight.json', preflight(parameters))
    info = read('experiments/results/2026-12-07/wildroad_finetune/summary.json')
    checkpoint = Path('runs/wildroad_finetune/best.pt')
    assert sha(checkpoint) == info['best_checkpoint_sha256']
    torch.set_num_threads(2)
    model = SegRoad(model_size='s').to('cuda')
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
    model.eval()
    generator = np.random.default_rng(20261212)
    records = []
    for tile, entry in zip(protocol['sample_ids'], protocol['samples']):
        begin = time.monotonic()
        image_file = Path('data/global_scale_ood_holdout')/Path(entry['image']['path']).name
        assert sha(image_file) == entry['image']['sha256']
        image = Image.open(image_file).convert('RGB'); assert image.size == (2048,2048)
        h = w = round(2048/(500/512)); scale = np.array([2048/h,2048/w])
        rgb = np.asarray(image.resize((w,h), Image.Resampling.BILINEAR))
        padded = np.pad(rgb, ((128,384),(128,384),(0,0)), mode='reflect')
        probability = np.empty((h,w), dtype=np.float32)
        with torch.inference_mode():
            for top in range(0,h,256):
                for left in range(0,w,256):
                    if time.monotonic()-started > 600: raise TimeoutError('Ten-minute prediction budget')
                    patch = padded[top:top+512,left:left+512].astype(np.float32)/255
                    tensor = torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).to('cuda')
                    logits,_ = model(tensor)
                    dh,dw = min(256,h-top),min(256,w-left)
                    probability[top:top+dh,left:left+dw] = torch.sigmoid(logits)[0,0,128:128+dh,128:128+dw].cpu().numpy()
        assert np.isfinite(probability).all() and 0 <= probability.min() <= probability.max() <= 1
        np.save(RUN/f'ood_{tile}.npy', probability)
        paths, rows = [], []
        for top in tile_origins(h):
            for left in tile_origins(w):
                part = probability[top:top+512,left:left+512]
                for first,last in predicted_pairs(part,generator,maximum=16):
                    if time.monotonic()-started > 600: raise TimeoutError('Candidate prediction budget')
                    path,_,_ = local_widest_shortest_path(part,first,last);path += [top,left]
                    rows.append(features(probability,path,scale));paths.append(path.tolist())
        values = scores(rows, parameters)
        for row, value in zip(rows, values): row['ternary_route'] = float(value)
        candidate_file = RUN/f'ood_{tile}_paths.json.gz'
        candidate_file.write_bytes(gzip.compress(json.dumps({'paths':paths,'rows':rows}).encode(),mtime=0))
        assert len(rows) <= 400
        records.append({'tile_id':tile,'source':f'ood_{tile}','model_hw':[h,w],'actual_gsd_yx':scale.tolist(),
            'image_sha256':entry['image']['sha256'],'probability_sha256':sha(RUN/f'ood_{tile}.npy'),
            'paths_sha256':sha(candidate_file),'candidate_count':len(rows),'seconds':time.monotonic()-begin})
        save(OUT/'prediction_progress.json', {'records':records})
        print(json.dumps({'predicted':tile,'candidates':len(rows),'seconds':records[-1]['seconds']}),flush=True)
        if len(records) == 1 and records[-1]['seconds'] > 90: raise RuntimeError('First-tile timing gate failed')
        if sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()) > 300_000_000: raise RuntimeError('Cache size gate')
    save(OUT/'predictions_frozen.json', {'records':records,'model_sha256':sha(checkpoint),
        'parameters_sha256':sha('experiments/results/2026-12-07/tolerance_models/summary.json'),
        'plan_sha256_lf':hashlib.sha256(PLAN.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        'ood_gt_reads_blocked':True,'seconds':time.monotonic()-started,
        'cache_bytes':sum(p.stat().st_size for p in RUN.iterdir() if p.is_file())})


def evaluate(protocol, started):
    frozen = read(OUT/'predictions_frozen.json'); assert len(frozen['records']) == 13
    assert frozen['plan_sha256_lf'] == hashlib.sha256(PLAN.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    with gzip.open('experiments/results/2026-12-11/ood_holdout/candidates.csv.gz','rt',newline='') as f:
        sam_rows = list(csv.DictReader(f))
    sam_frozen = read('experiments/results/2026-12-11/ood_holdout/predictions_frozen.json')
    records=[];order=[0,64,129]+[i for i in protocol['sample_ids'] if i not in (0,64,129)]
    for number,tile in enumerate(order):
        begin=time.monotonic();source=f'ood_{tile}'
        meta=next(r for r in frozen['records'] if r['tile_id']==tile)
        prob_file=RUN/f'{source}.npy';path_file=RUN/f'{source}_paths.json.gz'
        assert sha(prob_file)==meta['probability_sha256'] and sha(path_file)==meta['paths_sha256']
        p=np.load(prob_file,allow_pickle=False);scale=np.array(meta['actual_gsd_yx']);h,w=p.shape
        saved=json.loads(gzip.decompress(path_file.read_bytes()));paths=saved['paths'];rows=saved['rows']
        yy,xx=np.indices(p.shape);valid=(yy*scale[0]>=64)&(yy*scale[0]<=1984)&(xx*scale[1]>=64)&(xx*scale[1]<=1984)
        mask=(p>=.7)&valid;comp,_=ndimage.label(mask,structure=np.ones((3,3)))
        seg_pool=[]
        for i,path in enumerate(paths):
            path=np.array(path);physical=path*scale
            if not (np.all(physical>=64) and np.all(physical<=1984)):continue
            a,b=comp[tuple(path[0])],comp[tuple(path[-1])]
            if a and b and a!=b:seg_pool.append(i)
        seg_pool.sort(key=lambda i:(-rows[i]['ternary_route'],i))
        sam_file=Path('runs/ood_holdout')/source/'baseline.npz'
        assert sha(sam_file)==next(r['baseline_sha256'] for r in sam_frozen['records'] if r['tile_id']==tile)
        with np.load(sam_file,allow_pickle=False) as z:points=z['points_rc'];edges=z['accepted_undirected_edges']
        baseline_sam=weighted_graph(points,edges);_,sam_comp=connected_components(baseline_sam,directed=False)
        incident=baseline_sam.getnnz(axis=1)>0
        sam_pool=[r for r in sam_rows if r['source']==source and float(r['score_max'])<=.5 and incident[int(r['first'])]
            and incident[int(r['last'])] and sam_comp[int(r['first'])]!=sam_comp[int(r['last'])]]
        sam_pool.sort(key=lambda r:(-float(r['native_path']),int(r['first']),int(r['last'])))
        k=min(20,len(seg_pool),len(sam_pool));chosen_seg=seg_pool[:k]
        chosen_sam=[(int(r['first']),int(r['last'])) for r in sam_pool[:k]]
        universe=pixel_edge_universe(mask,[paths[i] for i in chosen_seg],scale)
        if universe['count']>500000:raise RuntimeError('Pixel-universe gate failed')
        be=universe['base_edges'];u,v,weights=universe['u'][be],universe['v'][be],universe['weights'][be]
        seg_graph=csr_matrix((np.r_[weights,weights],(np.r_[u,v],np.r_[v,u])),shape=(universe['count'],)*2)
        active=np.flatnonzero(seg_graph.getnnz(axis=1)>0)
        xy=np.column_stack(np.divmod(universe['vertices'][active],w))*scale
        entry=next(s for s in protocol['samples'] if s['graph']['path'].endswith(f'/region_{tile}_graph_gt.pickle'))
        gt_file=Path('data/global_scale_ood_holdout')/Path(entry['graph']['path']).name
        assert sha(gt_file)==entry['graph']['sha256']
        truth=clip_reference_graph(plain_graph(gt_file.read_bytes()),[64,64,1984,1984]);truth_points=np.array(truth['nodes'])
        original=np.array([i for i,identity in enumerate(truth['identities']) if identity[0]=='node'],dtype=int)
        targets=truth_points[original]
        if not len(active):raise RuntimeError('No active SegRoad controls')
        seg_offset,near=cKDTree(xy).query(targets);seg_known=set(np.flatnonzero(seg_offset<=4))
        old_count=len(points);points,edges,sam_chosen,sam_matched,sam_offset,_=node_first_edge_fallback(points,edges,targets)
        sam_graph=weighted_graph(points,edges);prefix=np.arange(min(16,old_count))
        assert np.allclose(selected_distances(baseline_sam,prefix),selected_distances(sam_graph,prefix))
        common=sorted(seg_known & set(map(int,sam_chosen)),key=lambda i:truth['identities'][original[i]][1])
        if len(common)<8 or len(common)**2*8*8>256*1024**2:raise RuntimeError('Common-control resource/coverage gate failed')
        lookup={int(v):j for j,v in enumerate(sam_chosen)};positions=np.array([lookup[i] for i in common])
        sam_controls=sam_matched[positions];seg_controls=active[near[common]]
        offsets={'SegRoad':seg_offset[common],'SAM_Road':sam_offset[positions]}
        reference=selected_distances(weighted_graph(truth_points,truth['edges']),original[common],16)
        before_seg=distances(universe,[],seg_controls,16);after_seg=distances(universe,list(range(k)),seg_controls,16)
        before_sam=selected_distances(sam_graph,sam_controls,16)
        after_sam=selected_distances(weighted_graph(points,[*edges,*chosen_sam]),sam_controls,16)
        assert np.allclose(dijkstra(seg_graph,directed=False,indices=seg_controls[:8])[:,seg_controls[:8]],before_seg[:8,:8])
        assert np.allclose(dijkstra(sam_graph,directed=False,indices=sam_controls[:8])[:,sam_controls[:8]],before_sam[:8,:8])
        outcomes={};_,gt_comp=connected_components(weighted_graph(truth_points,truth['edges']),directed=False)
        for name,before,after,graph,controls in [('SegRoad',before_seg,after_seg,seg_graph,seg_controls),('SAM_Road',before_sam,after_sam,sam_graph,sam_controls)]:
            assert np.allclose(before,before.T) and np.allclose(after,after.T) and np.allclose(np.diag(before),0) and np.allclose(np.diag(after),0)
            assert np.all(after<=before+1e-7)
            before=endpoint_attached_distances(before,offsets[name]);after=endpoint_attached_distances(after,offsets[name])
            zero=functional_losses(reference,before,before);assert zero['maximum_loss']==0 and zero['recovered_positive_pairs']==0
            result=functional_losses(reference,before,after);loss=result.pop('loss_vector');a,b=np.triu_indices(len(common),1)
            positive=np.isfinite(reference[a,b])&(reference[a,b]>0)
            result['maximum_shortening_loss']=float(np.where(positive,loss,0).max())
            def error(matrix):
                values=matrix[a,b][positive];ref=reference[a,b][positive];x=np.ones(len(ref));keep=np.isfinite(values)
                x[keep]=np.minimum(1,np.abs(values[keep]-ref[keep])/ref[keep]);return float(x.mean()) if len(x) else None
            result['baseline_mean_clipped_error']=error(before);result['after_mean_clipped_error']=error(after)
            count,labels=connected_components(graph,directed=False)
            counter=ConnectivityDamageCounter(count,labels[controls],gt_comp[original[common]],original[common])
            added=np.concatenate(universe['candidate_edges']) if k else np.array([],dtype=int)
            links=zip(universe['u'][added],universe['v'][added]) if name=='SegRoad' else chosen_sam
            for first,last in links:counter.link(labels[first],labels[last])
            assert counter.new_pairs==result['new_false_reachable_pairs']
            if positive.any():assert np.isclose(result['baseline_mean_clipped_error']-result['after_mean_clipped_error'],result['mean_distance_error_improvement'],atol=1e-12)
            result['independent_component_counter_passed']=True;outcomes[name]=result
        record={'source':source,'tile_id':tile,'common_controls':len(common),'clipped_original_nodes':len(original),
            'seg_matchable':len(seg_known),'sam_matchable':len(sam_chosen),'accepted_each':k,'seg_pool':len(seg_pool),'sam_pool':len(sam_pool),
            'reference_original_node_ids':[truth['identities'][original[i]][1] for i in common],
            'seg_selected_indices':chosen_seg,'sam_selected_edges':chosen_sam,'fixed_offsets_m':{n:v.tolist() for n,v in offsets.items()},
            'pixel_universe_nodes':universe['count'],'gt_sha256':sha(gt_file),'outcomes':outcomes,'seconds':time.monotonic()-begin}
        ref=GraphCorridorReference(truth,scale=1.)
        selected_support={}
        for name,polylines in [('SegRoad',[np.array(paths[i])*scale for i in chosen_seg]),
                               ('SAM_Road',[points[[a,b]] for a,b in chosen_sam])]:
            events=[]
            for polyline in polylines:
                samples=[]
                for first,last in zip(polyline,polyline[1:]):
                    steps=max(1,int(np.ceil(np.linalg.norm(last-first))))
                    samples.extend(np.linspace(first,last,steps+1)[:-1])
                samples=np.array([*samples,polyline[-1]])
                assert np.max(np.linalg.norm(np.diff(samples,axis=0),axis=1))<=1+1e-9
                strict,relaxed=[ref.evaluate(samples,radius=radius) for radius in (4.,8.)]
                assert not strict['graph_supported_proxy'] or relaxed['graph_supported_proxy']
                events.append({'path4':int(strict['graph_supported_proxy']),'path8':int(relaxed['graph_supported_proxy'])})
            selected_support[name]={'count':len(events),'positive4':sum(e['path4'] for e in events),
                'positive8':sum(e['path8'] for e in events),'events_in_selection_order':events}
        record['selected_path_support']=selected_support
        record['seconds']=time.monotonic()-begin
        np.savez_compressed(RUN/f'{source}_control_distances.npz',reference=reference,
            seg_before=endpoint_attached_distances(before_seg,offsets['SegRoad']),
            seg_after=endpoint_attached_distances(after_seg,offsets['SegRoad']),
            sam_before=endpoint_attached_distances(before_sam,offsets['SAM_Road']),
            sam_after=endpoint_attached_distances(after_sam,offsets['SAM_Road']))
        records.append(record);save(OUT/'evaluation_progress.json',{'records':records})
        print(json.dumps({q:record[q] for q in ('source','common_controls','accepted_each','outcomes','seconds')}),flush=True)
        if time.monotonic()-started>600:raise TimeoutError('Ten-minute function budget')
        if number==2 and time.monotonic()-started>120:raise RuntimeError('Three-source timing gate failed')
    result={'all_thirteen_completed':len(records)==13,'scope':'Post-hoc viewed13-tile common-control pipeline additions; not new independent testing, architecture-only comparison or safety guarantee',
        'records':records,'wall_seconds':time.monotonic()-started,'prediction_record_sha256':sha(OUT/'predictions_frozen.json'),
        'sam_summary_sha256':sha('experiments/results/2026-12-11/ood_holdout/summary.json')}
    result['macro']={name:{key:float(np.mean([r['outcomes'][name][key] for r in records if r['outcomes'][name][key] is not None])) for key in
        ('baseline_mean_clipped_error','after_mean_clipped_error','mean_distance_error_improvement')} for name in ('SegRoad','SAM_Road')}
    save(OUT/'summary.json',result);print(json.dumps({'completed_sources':len(records),'macro':result['macro'],'seconds':result['wall_seconds']}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('predict','evaluate'),required=True);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);RUN.mkdir(exist_ok=True);attempt=OUT/(args.phase+'_attempt.json')
    if attempt.exists():raise FileExistsError('Preserve original bounded attempt')
    started=time.monotonic();save(attempt,{'phase':args.phase,'budget_seconds':600,'helper_sha256':sha(__file__),'post_hoc':True,'new_training':False})
    try:
        protocol=read('experiments/results/2026-12-11/ood_holdout/protocol.json')
        parameters=read('experiments/results/2026-12-07/tolerance_models/summary.json')['models']['ternary_route']
        if args.phase=='predict':predict(protocol,parameters,started)
        else:evaluate(protocol,started)
    except Exception as error:
        save(OUT/(args.phase+'_failure.json'),{'type':type(error).__name__,'reason':str(error),'wall_seconds':time.monotonic()-started});raise


if __name__=='__main__':main()
