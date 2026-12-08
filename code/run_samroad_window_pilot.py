"""Pinned SAM-Road development windows; raw graph labels are not used in inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from samroad_inference_adapter import load_author_model,extract_author_points,query_pairs,SOURCE_COMMIT,SAM_COMMIT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=int,default=1,choices=(1,3))
    args=parser.parse_args()
    root=Path('runs/vendor/sam_road');output=Path('runs/samroad_windows');output.mkdir(parents=True,exist_ok=True)
    verified=json.loads(Path('runs/samroad_assets/verified.json').read_text())
    checkpoint=Path(verified['file']);assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==verified['sha256']
    torch.set_num_threads(2);torch.manual_seed(20261208)
    torch.backends.cudnn.benchmark=False
    started=time.monotonic();model,config,ast_hashes=load_author_model(root)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(weights['state_dict'],strict=True);del weights
    model.eval().to('cuda')
    records=[]
    for number in (2500,2501,2502)[:args.sources]:
        if time.monotonic()-started>900:raise TimeoutError('Fifteen-minute inference budget')
        target=output/str(number)
        if (target/'summary.json').exists():
            records.append(json.loads((target/'summary.json').read_text()));continue
        target.mkdir(parents=True,exist_ok=True)
        image_file=Path(f'data/global_scale_pilot/region_{number}_sat.png')
        image=np.array(Image.open(image_file).convert('RGB'));h,w=image.shape[:2];y=(h-512)//2;x=(w-512)//2
        crop=image[y:y+512,x:x+512];begin=time.monotonic()
        with torch.inference_mode():
            maps,features=model.infer_masks_and_img_features(torch.tensor(crop[None],dtype=torch.float32,device='cuda'))
            assert torch.isfinite(maps).all() and torch.isfinite(features).all()
            maps=maps[0].cpu().numpy()
            quantized=(maps*255).astype(np.uint8)
            points=extract_author_points(root,quantized[:,:,0],quantized[:,:,1],config)
            pairs,valid=query_pairs(points,config)
            if len(points):
                scores=model.infer_toponet(features,torch.tensor(points[None],device='cuda'),
                                          torch.tensor(pairs[None],device='cuda'),torch.tensor(valid[None],device='cuda'))
                scores=scores[0,:,:,0].cpu().numpy()
            else:
                scores=np.empty(valid.shape,dtype=np.float32)
            assert np.isfinite(scores[valid]).all()
        edges=pairs[valid];scores=scores[valid]
        np.savez_compressed(target/'prediction.npz',probability=maps,points_xy=points,query_edges=edges,edge_scores=scores,offset_rc=np.array([y,x]))
        Image.fromarray(crop).save(target/'input.png')
        record={'source':number,'original_hw':[h,w],'crop_yxhw':[y,x,512,512],'graph_nodes':len(points),
                'directed_query_edges':len(edges),'accepted_directed_edges':int((scores>config.TOPO_THRESHOLD).sum()),
                'road_pixels':int((quantized[:,:,1]>config.ROAD_THRESHOLD*255).sum()),
                'road_probability_min_max':[float(maps[:,:,1].min()),float(maps[:,:,1].max())],
                'keypoint_probability_min_max':[float(maps[:,:,0].min()),float(maps[:,:,0].max())],'seconds':time.monotonic()-begin,
                'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'image_sha256':hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest()}
        (target/'summary.json').write_text(json.dumps(record,indent=2));records.append(record)
        print(json.dumps(record),flush=True)
    metadata={'scope':'Fixed native 512px center windows, development only; not full benchmark reproduction',
              'source_commit':SOURCE_COMMIT,'sam_commit':SAM_COMMIT,'model':verified,'unchanged_method_ast_sha256':ast_hashes,
              'strict_state_dict':True,'weights_only':True,'thresholds':{'road':config.ROAD_THRESHOLD,'keypoint':config.ITSC_THRESHOLD,'edge':config.TOPO_THRESHOLD},
              'records':records,'wall_seconds':time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':
    main()
