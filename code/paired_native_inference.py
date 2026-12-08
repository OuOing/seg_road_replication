"""Score a second topology head inside the unchanged author's inference calls."""
from collections import defaultdict

import numpy as np
import torch

from samroad_inference_adapter import author_full_inferencer,rectangular_patch_info


def aggregate_contexts(points_rc,shape_hw,contexts):
    try:import rtree
    except ImportError:
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path('.venv/metric-tools').resolve()));import rtree
    points=np.asarray(points_rc)[:,::-1];tree=rtree.index.Index()
    for i,(x,y) in enumerate(points):tree.insert(i,(x,y,x,y))
    counts=defaultdict(float);base=defaultdict(float);alternate=defaultdict(float);cursor=0
    for _,(x0,y0),(x1,y1) in rectangular_patch_info(0,shape_hw,64,512,16):
        indices=list(tree.intersection((x0,y0,x1,y1)))
        if not indices:continue
        local,pairs,valid,old,new=contexts[cursor];cursor+=1
        assert np.array_equal(local,points[indices]-np.asarray([x0,y0],dtype=points.dtype))
        assert np.isfinite(old[valid]).all() and np.isfinite(new[valid]).all()
        for i,j in np.argwhere(valid):
            a,b=pairs[i,j];key=(indices[a],indices[b]);counts[key]+=1.;base[key]+=old[i,j];alternate[key]+=new[i,j]
    assert cursor==len(contexts)
    keys=np.asarray(list(counts),dtype=int).reshape(-1,2)
    return keys,np.asarray([base[k]/counts[k] for k in counts]),np.asarray([alternate[k]/counts[k] for k in counts])


def infer_paired(model,alternate_head,image,config,budget):
    """Retain exact query inputs and reuse already computed encoder features."""
    contexts=[];original=model.infer_toponet
    def paired(features,points,pairs,valid):
        budget()
        with torch.no_grad():
            old=original(features,points,pairs,valid)
            sampled=model.bilinear_sampler(features,points)
            new=alternate_head(points,sampled,pairs,valid)[1]
        assert points.shape[0]==1
        contexts.append((points[0].cpu().numpy(),pairs[0].cpu().numpy(),valid[0].cpu().numpy(),
                         old[0,:,:,0].cpu().numpy(),new[0,:,:,0].cpu().numpy()))
        return old
    original_masks=model.infer_masks_and_img_features
    def bounded_masks(*args,**kwargs):budget();return original_masks(*args,**kwargs)
    model.infer_toponet=paired;model.infer_masks_and_img_features=bounded_masks;capture={}
    try:
        infer=author_full_inferencer('runs/vendor/sam_road',capture=capture,shape_hw=image.shape[:2])
        nodes,edges,_,_=infer(model,image,config)
    finally:model.infer_toponet=original;model.infer_masks_and_img_features=original_masks
    keys,base,new=aggregate_contexts(nodes,image.shape[:2],contexts)
    lookup={tuple(map(int,e)):float(p) for e,p in zip(capture['query_edges'],capture['edge_scores'])}
    assert set(lookup)==set(map(tuple,keys))
    expected=np.asarray([lookup[tuple(k)] for k in keys]);error=float(np.max(np.abs(base-expected))) if len(base) else 0.
    assert error==0.,'Context reconstruction must exactly reproduce author aggregation'
    unique=np.asarray(sorted(set(tuple(sorted(map(int,e))) for e in edges)),dtype=int).reshape(-1,2)
    cache={**capture,'points_rc':nodes,'accepted_undirected_edges':unique}
    return cache,{'query_edges':keys,'edge_scores':new},error
