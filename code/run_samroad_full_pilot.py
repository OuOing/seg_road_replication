"""Run the pinned author's full-image inference with batch size one."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from samroad_inference_adapter import load_author_model,author_full_inferencer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=int,default=1,choices=(1,3))
    args=parser.parse_args()
    root=Path('runs/vendor/sam_road');output=Path('runs/samroad_full');output.mkdir(parents=True,exist_ok=True)
    verified=json.loads(Path('runs/samroad_assets/verified.json').read_text());checkpoint=Path(verified['file'])
    assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==verified['sha256']
    torch.set_num_threads(2);torch.manual_seed(20261208);torch.backends.cudnn.benchmark=False
    started=time.monotonic();model,config,ast_hashes=load_author_model(root)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(weights['state_dict'],strict=True);del weights
    model.eval().to('cuda');config.INFER_BATCH_SIZE=1
    for name in ('infer_masks_and_img_features','infer_toponet'):
        original=getattr(model,name)
        count=[0]
        def bounded(*args,_original=original,_count=count,_name=name,**kwargs):
            if time.monotonic()-started>900:raise TimeoutError('Full inference fifteen-minute budget')
            _count[0]+=1
            if _count[0]%32==0:print(json.dumps({'method':_name,'calls':_count[0],'seconds':time.monotonic()-started}),flush=True)
            return _original(*args,**kwargs)
        setattr(model,name,bounded)
    records=[]
    for number in (2500,2501,2502)[:args.sources]:
        target=output/str(number)
        if (target/'summary.json').exists():
            records.append(json.loads((target/'summary.json').read_text()));continue
        target.mkdir(parents=True,exist_ok=True);capture={};infer=author_full_inferencer(root,capture=capture)
        file=Path(f'data/global_scale_pilot/region_{number}_sat.png');image=np.array(Image.open(file).convert('RGB'))
        begin=time.monotonic();nodes,edges,_,_=infer(model,image,config)
        assert np.isfinite(capture['probability'][capture['covered']]).all()
        assert np.isfinite(capture['edge_scores']).all()
        undirected=sorted(set(tuple(sorted(map(int,edge))) for edge in edges))
        np.savez_compressed(target/'prediction.npz',points_rc=nodes,accepted_directed_edges=edges,
                            accepted_undirected_edges=np.asarray(undirected,dtype=int).reshape(-1,2),**capture)
        graph={'nodes':nodes.tolist(),'edges':[list(e) for e in undirected],'coordinate_order':'row,column','gsd_m':1.0}
        (target/'prediction.json').write_text(json.dumps(graph))
        record={'source':number,'shape_hw':list(image.shape[:2]),'nodes':len(nodes),'accepted_directed_edges':len(edges),
                'accepted_undirected_edges':len(undirected),'directed_queries':len(capture['edge_scores']),
                'covered_pixels':int(capture['covered'].sum()),'all_pixels':image.shape[0]*image.shape[1],
                'road_pixels_covered':int(((capture['probability'][:,:,1][capture['covered']]*255).astype(np.uint8)>config.ROAD_THRESHOLD*255).sum()),
                'seconds':time.monotonic()-begin,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
                'cache_sha256':hashlib.file_digest((target/'prediction.npz').open('rb'),'sha256').hexdigest(),
                'image_sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest()}
        (target/'summary.json').write_text(json.dumps(record,indent=2));records.append(record);print(json.dumps(record),flush=True)
        if len(records)==1 and record['seconds']>240:break
    (output/'summary.json').write_text(json.dumps({'scope':'Three fixed training-directory development images; authors full function, batch1',
                     'records':records,'model':verified,'unchanged_method_ast_sha256':ast_hashes,
                     'thresholds':{'road':config.ROAD_THRESHOLD,'keypoint':config.ITSC_THRESHOLD,'edge':config.TOPO_THRESHOLD},
                     'inference_patches_per_edge':config.INFER_PATCHES_PER_EDGE,'sample_margin_px':config.SAMPLE_MARGIN,
                     'batch_size':config.INFER_BATCH_SIZE,'wall_seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':
    main()
