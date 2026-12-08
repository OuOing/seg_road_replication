"""Frozen GT/predicted-query corpus for a controlled target alignment pilot."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from clip_reference_graph import clip_reference_graph
from graph_corridor import GraphCorridorReference
from samroad_domain_data import graph_generator
from samroad_inference_adapter import extract_author_points,query_pairs


def path_targets(points_xy,pairs,valid,origin_rc,scale_rc,reference,check_nested=False):
    points=(np.asarray(points_xy,dtype=np.float32)[:,::-1]+origin_rc)*scale_rc
    active=np.asarray(pairs)[valid];unique=sorted(set(tuple(sorted(map(int,p))) for p in active))
    values={};nested=0
    for first,last in unique:
        ends=points[[first,last]];length=float(np.linalg.norm(ends[1]-ends[0]))
        if length<=0:raise ValueError('Valid zero-length path supervision')
        path=np.linspace(*ends,max(2,int(np.ceil(length))+1))
        value=bool(reference.evaluate(path,4)['graph_supported_proxy']);values[(first,last)]=value
        if check_nested and nested<10:
            relaxed=bool(reference.evaluate(path,8)['graph_supported_proxy']);assert not value or relaxed;nested+=1
    labels=np.zeros(valid.shape,dtype=np.float32)
    labels[valid]=[values[tuple(sorted(map(int,p)))] for p in active]
    return labels,{'unique_paths':len(unique),'positive_unique_paths':sum(values.values()),'nested_checks':nested}


def prepare_corpus(model,config,run,out,budget):
    data_root=Path('data/wildroad_train');prepared=json.loads((data_root/'prepared.json').read_text())
    patches=prepared['patches'];source_meta={r['source']:r for r in prepared['sources']}
    embedding_root=Path('runs/samroad_domain_decoder/embeddings')
    embeddings={r['stem']:r for r in json.loads(Path('experiments/results/2026-12-08/samroad_domain_decoder/embeddings.json').read_text())['records']}
    graphs={};generators={};records=[];total_bytes=0
    first_sources=sorted({p['source'] for p in patches if p['role']=='backbone_fit'})[:3]
    ordered=[p for p in patches if p['source'] in first_sources]+[p for p in patches if p['source'] not in first_sources]
    index_by_stem={p['stem']:i for i,p in enumerate(patches)}
    folder=run/'corpus';folder.mkdir(parents=True,exist_ok=True)
    for index,patch in enumerate(ordered):
        budget();source=patch['source'];meta=source_meta[source]
        scale=np.array([meta['height']*.3/meta['grid_hw'][0],meta['width']*.3/meta['grid_hw'][1]])
        if source not in graphs:
            graphs[source]=json.loads((data_root/'graphs_json'/(source+'.json')).read_text())
            generators[source]=graph_generator('runs/vendor/sam_road',config,graphs[source],gsd=scale[::-1])
        graph=graphs[source];origin=np.array([patch['top'],patch['left']]);meters={**graph,'nodes':(np.asarray(graph['nodes'])*.3).tolist()}
        reference=GraphCorridorReference(clip_reference_graph(meters,[*(origin*scale),*((origin+512)*scale)]),scale=1)
        seed=20261208+index_by_stem[patch['stem']];np.random.seed(seed)
        gt_points,samples=generators[source].sample_patch(((patch['left'],patch['top']),(patch['left']+512,patch['top']+512)))
        gt_points=gt_points.astype(np.float32);gt_pairs,gt_bfs,gt_valid=map(np.asarray,zip(*samples));gt_pairs=gt_pairs.astype(np.int64)
        file=embedding_root/(patch['stem']+'.npy')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==embeddings[patch['stem']]['embedding_sha256']
        features=torch.from_numpy(np.load(file,allow_pickle=False)).to('cuda',memory_format=torch.channels_last)
        with torch.no_grad():probability=torch.sigmoid(model.map_decoder(features))[0].permute(1,2,0).cpu().numpy()
        masks=(probability*255).astype(np.uint8)
        native_points=extract_author_points('runs/vendor/sam_road',masks[:,:,0],masks[:,:,1],config).astype(np.float32)
        native_pairs,native_valid=query_pairs(native_points,config)
        common=bool(gt_valid.any() and native_valid.any());selection=bool(native_valid.any())
        labels_gt=np.zeros(gt_valid.shape,dtype=np.float32);labels_native=np.zeros(native_valid.shape,dtype=np.float32)
        counts_gt={'unique_paths':0,'positive_unique_paths':0,'nested_checks':0};counts_native=dict(counts_gt)
        if common or (patch['role']=='backbone_select' and selection):
            if gt_valid.any():labels_gt,counts_gt=path_targets(gt_points,gt_pairs,gt_valid,origin,scale,reference,source in first_sources)
            labels_native,counts_native=path_targets(native_points,native_pairs,native_valid,origin,scale,reference,source in first_sources)
        choices=np.random.default_rng(seed).choice(np.flatnonzero(native_valid.any(axis=1)),size=512,replace=True) if selection else np.zeros(512,dtype=int)
        target=folder/(patch['stem']+'.npz')
        np.savez_compressed(target,gt_points=gt_points,gt_pairs=gt_pairs,gt_bfs=gt_bfs.astype(np.float32),gt_path=labels_gt,gt_valid=gt_valid,
                            native_points=native_points,native_pairs=native_pairs,native_path=labels_native,native_valid=native_valid,native_train_rows=choices)
        total_bytes+=target.stat().st_size
        if total_bytes>500_000_000:raise ValueError('Target-corpus storage budget exceeded')
        record={**patch,'actual_gsd_yx':scale.tolist(),'common_train_eligible':common,'native_selection_eligible':selection,
                'gt_valid_queries':int(gt_valid.sum()),'native_valid_queries':int(native_valid.sum()),'gt_counts':counts_gt,'native_counts':counts_native,
                'corpus_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
        records.append(record)
        if index+1==sum(p['source'] in first_sources for p in ordered):
            assert len({r['source'] for r in records if r['common_train_eligible']})>=2,'Three-source common-query gate failed'
            print(json.dumps({'three_source_corpus_gate_passed':True}),flush=True)
        if (index+1)%32==0:print(json.dumps({'prepared_patches':index+1,'eligible':sum(r['common_train_eligible'] for r in records)}),flush=True)
    report={'records':records,'total_bytes':total_bytes,'first_fit_sources':first_sources,
            'gt_actual_scale':True,'source_role_counts':prepared['role_counts']}
    (out/'corpus.json').write_text(json.dumps(report,indent=2));return records
