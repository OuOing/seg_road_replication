"""Replay the baseline context and score one new head on fixed native nodes."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
import copy

import numpy as np
from PIL import Image
import scipy
import torch

from analyze_samroad_native_confidence import metric
from finetune_samroad_domain import signature
from samroad_domain_data import dependency_paths
from samroad_inference_adapter import load_author_model,rectangular_patch_info


def main():
    start=time.monotonic();run=Path('runs/target_alignment_native');run.mkdir(parents=True,exist_ok=True)
    out=Path('experiments/results/2026-12-08/target_alignment_native');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing native alignment evaluation')
    trained=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text())
    assert trained['native_path_expansion_gate_passed']
    frozen=json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text());assert frozen['processed_sources']==14
    dependency_paths();import rtree
    torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road')
    base_file=Path('runs/samroad_domain_decoder/best.pt')
    assert hashlib.file_digest(base_file.open('rb'),'sha256').hexdigest()==trained['protocol']['base_checkpoint_sha256']
    model.load_state_dict(torch.load(base_file,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    assert signature(model.image_encoder)==trained['protocol']['encoder_sha256']
    assert signature(model.map_decoder)==trained['protocol']['map_decoder_sha256']
    for name in ('gt_bfs','gt_path'):
        state=torch.load(Path('runs/target_alignment')/(name+'_best.pt'),map_location='cpu',weights_only=True)['topo_state_dict']
        assert all(torch.equal(value,state[key]) for key,value in model.topo_net.state_dict().items())
    new_head=copy.deepcopy(model.topo_net)
    head_file=Path('runs/target_alignment/native_path_best.pt')
    assert hashlib.file_digest(head_file.open('rb'),'sha256').hexdigest()==trained['head_sha256']['native_path']
    new_head.load_state_dict(torch.load(head_file,map_location='cpu',weights_only=True)['topo_state_dict'],strict=True)
    model.eval().to('cuda');new_head.eval().to('cuda');records=[];native_scores={};total_bytes=0
    for source_index,record in enumerate(frozen['records']):
        begin=time.monotonic();source=record['source'];file=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['cache_sha256']
        with np.load(file,allow_pickle=False) as cache:
            points=cache['points_rc'][:,::-1].copy();old_edges=cache['query_edges'];old_scores=cache['edge_scores']
        image_file=Path(f'data/wildroad_train/raw/{source}.jpg');assert hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest()==record['image_sha256']
        gh,gw=record['model_hw'];image=np.array(Image.open(image_file).convert('RGB').resize((gw,gh),Image.Resampling.BILINEAR))
        tree=rtree.index.Index()
        for i,(x,y) in enumerate(points):tree.insert(i,(x,y,x,y))
        sums=[defaultdict(float),defaultdict(float)];counts=defaultdict(float);windows=0
        for _,(x0,y0),(x1,y1) in rectangular_patch_info(0,(gh,gw),64,512,16):
            if time.monotonic()-start>600:raise TimeoutError('Ten-minute fixed-node scoring budget')
            indices=list(tree.intersection((x0,y0,x1,y1)));n=len(indices)
            if not n:continue
            local=points[indices]-np.array([x0,y0],dtype=points.dtype)
            _,neighbors=scipy.spatial.KDTree(local).query(local,k=17,distance_upper_bound=64);neighbors=neighbors[:,1:]
            sources=np.tile(np.arange(n)[:,None],(1,16));valid=neighbors<n
            if not valid.any():continue
            pairs=np.stack([sources,np.where(valid,neighbors,sources)],axis=-1)
            with torch.no_grad():
                rgb=torch.tensor(image[None,y0:y1,x0:x1],dtype=torch.float32,device='cuda')
                features=model.image_encoder((rgb.permute(0,3,1,2)-model.pixel_mean)/model.pixel_std)
                pts=torch.tensor(local[None],device='cuda');q=torch.tensor(pairs[None],device='cuda');v=torch.tensor(valid[None],device='cuda')
                sampled=model.bilinear_sampler(features,pts)
                values=[head(pts,sampled,q,v)[1][0,:,:,0].cpu().numpy() for head in (model.topo_net,new_head)]
            assert all(np.isfinite(value[valid]).all() for value in values)
            for i,j in np.argwhere(valid):
                a,b=pairs[i,j];key=(indices[a],indices[b]);counts[key]+=1.
                for total,value in zip(sums,values):total[key]+=value[i,j]
            windows+=1
        lookup={tuple(map(int,e)):float(p) for e,p in zip(old_edges,old_scores)}
        assert set(counts)==set(lookup),'Original query context changed'
        reproduced=np.array([sums[0][key]/counts[key] for key in lookup]);expected=np.array(list(lookup.values()))
        assert np.allclose(reproduced,expected,atol=1e-6,rtol=1e-5),'Original score replay failed'
        scores=np.array([sums[1][key]/counts[key] for key in lookup]);edge_keys=np.asarray(list(lookup),dtype=int)
        target=run/(source+'.npz');np.savez_compressed(target,query_edges=edge_keys,edge_scores=scores)
        total_bytes+=target.stat().st_size
        if total_bytes>100_000_000:raise ValueError('Additional score cache cap exceeded')
        grouped={}
        for (a,b),score in zip(edge_keys,scores):
            key=tuple(sorted((int(a),int(b))));grouped[key]=max(grouped.get(key,0.),float(score))
        native_scores[source]=grouped
        item={'source':source,'directed_queries':len(lookup),'unique_queries':len(grouped),'scored_windows':windows,
              'baseline_max_absolute_error':float(np.abs(reproduced-expected).max()) if len(expected) else 0.,
              'baseline_replay_passed':True,'seconds':time.monotonic()-begin,'cache_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
        records.append(item);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(item),flush=True)
        if source_index==2 and any(r['seconds']>=120 for r in records):break
    if len(records)!=14:raise RuntimeError('No partial pooled score comparison')
    with gzip.open('experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz','rt',newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    sources=np.array([r['source'] for r in rows]);y=np.array([r['graph_supported_proxy_4m']=='True' for r in rows],dtype=int)
    y8=np.array([r['graph_supported_proxy_8m']=='True' for r in rows],dtype=int)
    assert len(rows)==18392 and y.sum()==4959 and y8.sum()==9846
    old=np.array([float(r['score_max']) for r in rows]);new=np.array([native_scores[r['source']][(int(r['first']),int(r['last']))] for r in rows])
    result_rows=[{'source':r['source'],'first':r['first'],'last':r['last'],'label4':int(y[i]),'label8':int(y8[i]),'baseline':float(old[i]),'native_path':float(new[i])} for i,r in enumerate(rows)]
    raw_file=run/'predictions.csv'
    with raw_file.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result_rows[0]));writer.writeheader();writer.writerows(result_rows)
    raw=raw_file.read_bytes();(out/'predictions.csv.gz').write_bytes(gzip.compress(raw,compresslevel=9,mtime=0))
    groups=[np.flatnonzero(sources==s) for s in sorted(set(sources))];rng=np.random.default_rng(20261208);delta={'ap':[],'brier':[]}
    for _ in range(1000):
        selected=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);a,b=metric(y[selected],old[selected]),metric(y[selected],new[selected])
        delta['brier'].append(b['brier']-a['brier'])
        if a['ap'] is not None and b['ap'] is not None:delta['ap'].append(b['ap']-a['ap'])
    by_source=[]
    for source,indices in zip(sorted(set(sources)),groups):
        entry={'source':source,'baseline':metric(y[indices],old[indices]),'native_path':metric(y[indices],new[indices])}
        for name,p in (('baseline',old[indices]),('native_path',new[indices])):
            accepted=p>.5;entry[name]['accepted']=int(accepted.sum());entry[name]['accepted_strict_negative']=int(((y[indices]==0)&accepted).sum())
            entry[name]['accepted_relaxed_negative']=int(((y8[indices]==0)&accepted).sum())
        by_source.append(entry)
    report={'scope':'Fourteen previously used connection-fit sources; fixed nodes, paths and labels; development only',
            'records':records,'candidate_count':len(rows),'baseline':metric(y,old),'native_path':metric(y,new),
            'relaxed_sensitivity':{'baseline':metric(y8,old),'native_path':metric(y8,new)},'sources':by_source,
            'paired_frozen_prediction_bootstrap':{key:{'mean':float(np.mean(value)),'ci95':np.quantile(value,[.025,.975]).tolist()} for key,value in delta.items()},
            'selected_head_sha256':trained['head_sha256']['native_path'],'raw_csv_sha256':hashlib.sha256(raw).hexdigest(),
            'wall_seconds':time.monotonic()-start,'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_target_alignment_native_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'baseline':report['baseline'],'new':report['native_path'],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()
