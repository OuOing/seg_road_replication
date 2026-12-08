"""Inference-only extraction from pinned author code; no training-framework shims.

Vendor sources stay outside Git. Network/forward statements are author code;
constructor training losses/metrics and SAM initialization are omitted before
strict loading of the complete released checkpoint.
"""
import ast
from collections import defaultdict
import copy
from functools import partial
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import scipy
import torch
from torch import nn
import torch.nn.functional as F


SOURCE_COMMIT='04b67c503f120ecff2b2dc5a2041ea6d300e306a'
SAM_COMMIT='6fdee8f2727f4506cfbbe553e23b895e27956588'


def author_definitions(path,names,namespace):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in selected}!=set(names):raise ValueError('Author definitions changed')
    module=ast.Module(body=selected,type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)


def load_author_model(root):
    root=Path(root);sys.path.insert(0,str(root.resolve()))
    manifest=Path(__file__).resolve().parents[1]/'experiments/results/2026-12-08/samroad_assets/source_manifest.json'
    import json
    for entry in json.loads(manifest.read_text())['entries']:
        data=(root/entry['path']).read_bytes()
        digest=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if digest!=entry['git_blob']:
            raise ValueError('Vendor source differs from pinned author blob: '+entry['path'])
    from sam.segment_anything.modeling import ImageEncoderViT,MaskDecoder,PromptEncoder,TwoWayTransformer
    from sam.segment_anything.modeling.common import LayerNorm2d
    namespace=dict(__name__='samroad_author_inference',torch=torch,nn=nn,F=F,partial=partial,math=math,copy=copy,
                   ImageEncoderViT=ImageEncoderViT,MaskDecoder=MaskDecoder,
                   PromptEncoder=PromptEncoder,TwoWayTransformer=TwoWayTransformer,LayerNorm2d=LayerNorm2d)
    source=(root/'model.py').read_text(encoding='utf-8');tree=ast.parse(source)
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    target=next(n for n in classes if n.name=='SAMRoad')
    unchanged={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
               for n in target.body if isinstance(n,ast.FunctionDef) and n.name in ('infer_masks_and_img_features','infer_toponet','forward','resize_sam_pos_embed')}
    target.bases=[ast.Attribute(value=ast.Name(id='nn',ctx=ast.Load()),attr='Module',ctx=ast.Load())]
    target.body=[n for n in target.body if isinstance(n,ast.FunctionDef) and n.name in ('__init__',*unchanged)]
    init=next(n for n in target.body if n.name=='__init__')
    cut=next(i for i,n in enumerate(init.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='self.config.FOCAL_LOSS')
    init.body=init.body[:cut]
    module=ast.Module(body=classes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(root/'model.py'),'exec'),namespace)
    config={}
    for line in (root/'config/toponet_vitb_512_cityscale.yaml').read_text().splitlines():
        line=line.split('#',1)[0].strip()
        if not line:continue
        key,value=line.split(':',1)
        config[key.strip()]=ast.literal_eval(value.strip())
    return namespace['SAMRoad'](SimpleNamespace(**config)),SimpleNamespace(**config),unchanged


def extract_author_points(root,keypoint,road,config):
    namespace={'np':np,'scipy':scipy}
    author_definitions(Path(root)/'graph_utils.py',{'nms_points'},namespace)
    author_definitions(Path(root)/'graph_extraction.py',{'get_points_and_scores_from_mask','extract_graph_points'},namespace)
    return namespace['extract_graph_points'](keypoint,road,config)


def query_pairs(points,config):
    """The author's KDTree query for one unpadded inference window."""
    count=len(points)
    _,neighbors=scipy.spatial.KDTree(points).query(points,k=config.MAX_NEIGHBOR_QUERIES+1,
                                                  distance_upper_bound=config.NEIGHBOR_RADIUS)
    neighbors=neighbors[:,1:]
    sources=np.tile(np.arange(count)[:,None],(1,config.MAX_NEIGHBOR_QUERIES))
    valid=neighbors<count
    targets=np.where(valid,neighbors,sources)
    return np.stack([sources,targets],axis=-1),valid


def rectangular_patch_info(image_index,shape_hw,sample_margin,patch_size,patches_per_edge):
    height,width=shape_hw
    if min(height,width)<patch_size+2*sample_margin:raise ValueError('Image too small for declared margin and window')
    xs=[round(x) for x in np.linspace(sample_margin,width-patch_size-sample_margin,patches_per_edge)]
    ys=[round(y) for y in np.linspace(sample_margin,height-patch_size-sample_margin,patches_per_edge)]
    return [(image_index,(x,y),(x+patch_size,y+patch_size)) for x in xs for y in ys]


def author_full_inferencer(root,device='cuda',capture=None,shape_hw=None):
    """Load original full-image function, optionally inserting output captures."""
    root=Path(root)
    try:
        import rtree
    except ImportError:
        sys.path.insert(0,str(Path('.venv/metric-tools').resolve()))
        import rtree
    namespace=dict(np=np,torch=torch,scipy=scipy,rtree=rtree,defaultdict=defaultdict,
                   args=SimpleNamespace(device=device),
                   graph_extraction=SimpleNamespace(extract_graph_points=lambda a,b,c:extract_author_points(root,a,b,c)))
    author_definitions(root/'dataset.py',{'get_patch_info_one_img'},namespace)
    if shape_hw is not None:
        namespace['get_patch_info_one_img']=lambda image_index,image_size,margin,patch,number:rectangular_patch_info(image_index,shape_hw,margin,patch,number)
    tree=ast.parse((root/'inferencer.py').read_text(encoding='utf-8'))
    names={'crop_img_patch','get_batch_img_patches','infer_one_img'}
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    target=next(n for n in functions if n.name=='infer_one_img')
    if capture is not None:
        namespace['capture']=capture
        capture.update(query_edges=np.empty((0,2),dtype=int),edge_scores=np.empty(0))
        index=next(i for i,n in enumerate(target.body) if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='fused_keypoint_mask' for t in n.targets)
                   and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='numpy')
        code="capture['covered']=(pixel_counter>0).cpu().numpy()\ncapture['probability']=torch.stack([fused_keypoint_mask,fused_road_mask],dim=-1).cpu().numpy()"
        target.body[index:index]=ast.parse(code).body
        # This is the final return, after the author's edge aggregation loop.
        end=max(i for i,n in enumerate(target.body) if isinstance(n,ast.Return))
        code="capture['query_edges']=np.asarray(list(edge_scores),dtype=int).reshape(-1,2)\ncapture['edge_scores']=np.asarray([value/edge_counts[edge] for edge,value in edge_scores.items()])"
        target.body[end:end]=ast.parse(code).body
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(root/'inferencer.py'),'exec'),namespace)
    return namespace['infer_one_img']
