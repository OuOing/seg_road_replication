"""Freeze native SAM-Road outputs on connection-fit sources only."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from samroad_inference_adapter import load_author_model,author_full_inferencer


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/samroad_fit_cohort');out.mkdir(parents=True,exist_ok=True)
    run=Path('runs/samroad_fit_cohort');run.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing native fit-cohort evidence')
    trained=json.loads(Path('experiments/results/2026-12-08/samroad_domain_decoder/summary.json').read_text())
    assert trained['learnability_gate_passed'];checkpoint=Path('runs/samroad_domain_decoder/best.pt')
    assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==trained['best_checkpoint_sha256']
    roles=json.loads(Path('data/wildroad_train/source_roles.json').read_text());sources=sorted(roles['connection_fit'])
    assert len(sources)==14 and not set(sources)&set(roles['backbone_fit']+roles['backbone_select'])
    torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    model.eval().to('cuda');config.INFER_BATCH_SIZE=1
    for method in ('infer_masks_and_img_features','infer_toponet'):
        original=getattr(model,method)
        def bounded(*args,_original=original,**kwargs):
            if time.monotonic()-start>600:raise TimeoutError('Declared ten-minute inference budget')
            return _original(*args,**kwargs)
        setattr(model,method,bounded)
    records=[];total_bytes=0
    for index,source in enumerate(sources):
        if time.monotonic()-start>600:break
        folder=run/source;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists():raise FileExistsError('Existing source cache; explicit replay needed')
        file=Path(f'data/wildroad_train/raw/{source}.jpg');image=Image.open(file).convert('RGB');width,height=image.size
        gh,gw=round(height*.3/(500/512)),round(width*.3/(500/512));rgb=np.array(image.resize((gw,gh),Image.Resampling.BILINEAR))
        scale=np.array([height*.3/gh,width*.3/gw]);capture={};infer=author_full_inferencer('runs/vendor/sam_road',capture=capture,shape_hw=(gh,gw))
        begin=time.monotonic();nodes,edges,_,_=infer(model,rgb,config)
        assert np.isfinite(capture['probability'][capture['covered']]).all() and np.isfinite(capture['edge_scores']).all()
        unique=sorted(set(tuple(sorted(map(int,e))) for e in edges))
        path=folder/'prediction.npz'
        np.savez_compressed(path,points_rc=nodes,accepted_directed_edges=edges,
                            accepted_undirected_edges=np.asarray(unique,dtype=int).reshape(-1,2),**capture)
        total_bytes+=path.stat().st_size
        if total_bytes>2_000_000_000:raise ValueError('Declared cohort cache limit exceeded')
        record={'source':source,'role':'connection_fit','original_hw':[height,width],'model_hw':[gh,gw],'actual_gsd_yx':scale.tolist(),
                'nodes':len(nodes),'edges':len(unique),'directed_queries':len(capture['edge_scores']),
                'covered_pixels':int(capture['covered'].sum()),'all_model_pixels':gh*gw,'cache_bytes':path.stat().st_size,
                'seconds':time.monotonic()-begin,'cache_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
                'image_sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest()}
        (folder/'summary.json').write_text(json.dumps(record,indent=2));records.append(record)
        (out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
        if index==2 and (sum(r['nodes']>0 for r in records)<2 or any(r['seconds']>=120 for r in records)):break
    (out/'summary.json').write_text(json.dumps({'scope':'Fourteen connection-fit sources only; frozen predictions, no calibration/development labels',
            'planned_sources':14,'processed_sources':len(records),'records':records,'total_cache_bytes':total_bytes,
            'model_sha256':trained['best_checkpoint_sha256'],'wall_seconds':time.monotonic()-start,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_samroad_fit_cohort_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()},indent=2))


if __name__=='__main__':main()
