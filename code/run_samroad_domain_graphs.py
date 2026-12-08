"""Paired fixed WildRoad full-image inference after the domain learning gate."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from finetune_samroad_domain import signature
from samroad_inference_adapter import load_author_model,author_full_inferencer


def main():
    started=time.monotonic();root=Path('runs/samroad_domain_graphs');root.mkdir(parents=True,exist_ok=True)
    out=Path('experiments/results/2026-12-08/samroad_domain_graphs');out.mkdir(parents=True,exist_ok=True)
    if (out/'inference.json').exists():raise FileExistsError('Existing paired inference')
    trained=json.loads(Path('experiments/results/2026-12-08/samroad_domain_decoder/summary.json').read_text())
    if not trained['learnability_gate_passed']:raise ValueError('Domain learning gate failed; graph expansion not allowed')
    model,config,_=load_author_model('runs/vendor/sam_road');torch.set_num_threads(2);config.INFER_BATCH_SIZE=1
    initial_file=Path('runs/samroad_assets/cityscale_vitb_512_e10.ckpt');adapted_file=Path('runs/samroad_domain_decoder/best.pt')
    assert hashlib.file_digest(adapted_file.open('rb'),'sha256').hexdigest()==trained['best_checkpoint_sha256']
    assert hashlib.file_digest(initial_file.open('rb'),'sha256').hexdigest()==trained['protocol']['model']['sha256']
    weights=torch.load(initial_file,map_location='cpu',weights_only=True);initial=weights['state_dict'];del weights
    adapted=torch.load(adapted_file,map_location='cpu',weights_only=True)['state_dict']
    model.load_state_dict(initial,strict=True);assert signature(model.image_encoder)==trained['protocol']['encoder_tensor_sha256']
    model.load_state_dict(adapted,strict=True);assert signature(model.image_encoder)==trained['protocol']['encoder_tensor_sha256']
    model.eval().to('cuda');records=[]
    for source_index,source in enumerate(('data154','data155','data156')):
        pair_start=time.monotonic();file=Path(f'data/wildroad_validation/raw/{source}.jpg')
        image=Image.open(file).convert('RGB');width,height=image.size;gsd=500/512
        gh,gw=round(height*.3/gsd),round(width*.3/gsd);rgb=np.array(image.resize((gw,gh),Image.Resampling.BILINEAR))
        physical_scale=np.array([height*.3/gh,width*.3/gw])
        for name,state in (('initial',initial),('adapted',adapted)):
            if time.monotonic()-started>900:raise TimeoutError('Paired full-image fifteen-minute budget')
            folder=root/source/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'summary.json').exists():records.append(json.loads((folder/'summary.json').read_text()));continue
            model.load_state_dict(state,strict=True);capture={}
            infer=author_full_inferencer('runs/vendor/sam_road',capture=capture,shape_hw=(gh,gw));begin=time.monotonic()
            nodes,edges,_,_=infer(model,rgb,config)
            assert np.isfinite(capture['probability'][capture['covered']]).all() and np.isfinite(capture['edge_scores']).all()
            unique=sorted(set(tuple(sorted(map(int,e))) for e in edges))
            np.savez_compressed(folder/'prediction.npz',points_rc=nodes,accepted_directed_edges=edges,
                                accepted_undirected_edges=np.asarray(unique,dtype=int).reshape(-1,2),**capture)
            graph={'nodes':(nodes*physical_scale).tolist(),'edges':[list(e) for e in unique],'coordinate_order':'row,column meters'}
            (folder/'prediction_meters.json').write_text(json.dumps(graph))
            record={'source':source,'condition':name,'original_hw':[height,width],'model_hw':[gh,gw],
                    'actual_gsd_yx':physical_scale.tolist(),'nodes':len(nodes),'edges':len(unique),'directed_queries':len(capture['edge_scores']),
                    'covered_pixels':int(capture['covered'].sum()),'all_model_pixels':gh*gw,
                    'covered_rectangle_meters':[float(64*physical_scale[0]),float(64*physical_scale[1]),float((gh-64)*physical_scale[0]),float((gw-64)*physical_scale[1])],
                    'seconds':time.monotonic()-begin,'cache_sha256':hashlib.file_digest((folder/'prediction.npz').open('rb'),'sha256').hexdigest(),
                    'image_sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest()}
            (folder/'summary.json').write_text(json.dumps(record,indent=2));records.append(record)
            (out/'inference_progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
        if source_index==0 and time.monotonic()-pair_start>240:break
    (out/'inference.json').write_text(json.dumps({'scope':'Three previously viewed development sources; paired fixed initial/adapted graph models',
            'records':records,'adapted_checkpoint_sha256':trained['best_checkpoint_sha256'],'initial_checkpoint_sha256':trained['protocol']['model']['sha256'],
            'batch_size':1,'patches_per_axis':16,'margin_px':64,'thresholds':{'road':.364,'keypoint':.248,'edge':.5},
            'wall_seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':main()
