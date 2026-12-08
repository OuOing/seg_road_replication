"""Native-ID supervision and pinned author graph sampling for domain adaptation."""
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import scipy
from shapely.geometry import Point,LineString
import torch

from samroad_inference_adapter import author_definitions


def dependency_paths():
    for directory in ('.venv/samroad-tools','.venv/metric-tools'):
        path=str(Path(directory).resolve())
        if path not in sys.path:sys.path.insert(0,path)


def author_graph_helpers(root):
    dependency_paths()
    import igraph as ig
    import rtree
    namespace=dict(np=np,scipy=scipy,ig=ig,rtree=rtree,deque=deque,Point=Point,LineString=LineString)
    names={'get_line_bbox','find_intersection','find_crossover_points','subdivide_graph','nms_points','bfs_with_conditions'}
    author_definitions(Path(root)/'graph_utils.py',names,namespace)
    def from_native(graph,transform):
        result=ig.Graph(len(graph['nodes']),graph['edges'])
        result.vs['point']=transform(np.asarray(graph['nodes'],dtype=float))
        return result
    namespace['igraph_from_adj_dict']=from_native
    return SimpleNamespace(**namespace)


def graph_generator(root,config,graph,gsd=500/512):
    dependency_paths()
    import rtree
    helpers=author_graph_helpers(root)
    namespace=dict(np=np,scipy=scipy,rtree=rtree,graph_utils=helpers)
    author_definitions(Path(root)/'dataset.py',{'GraphLabelGenerator'},namespace)
    return namespace['GraphLabelGenerator'](config,graph,lambda points:points[:,::-1]*.3/gsd)


def supervision(graph,patch,gsd=500/512):
    dependency_paths()
    import cv2
    points=np.asarray(graph['nodes'],dtype=float)*.3/gsd-np.array([patch['top'],patch['left']])
    road=np.zeros((512,512),dtype=np.uint8);keypoint=road.copy()
    edges=np.asarray(graph['edges'],dtype=int);degree=np.bincount(edges.ravel(),minlength=len(points))
    coordinates=points[:,::-1].astype(np.int32)
    for a,b in edges:cv2.line(road,tuple(coordinates[a]),tuple(coordinates[b]),255,3)
    for xy in coordinates[(degree!=2)&(degree>0)]:cv2.circle(keypoint,tuple(xy),3,255,-1)
    return np.stack([keypoint,road],axis=-1).astype(np.float32)/255


class DomainData:
    def __init__(self,config,cache):
        self.config=config;self.root=Path('data/wildroad_train');self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.preparation=json.loads((self.root/'prepared.json').read_text());self.graphs={};self.generators={}
        self.patches=self.preparation['patches']

    def generator(self,source):
        if source not in self.generators:
            graph=json.loads((self.root/'graphs_json'/(source+'.json')).read_text())
            self.graphs[source]=graph
            self.generators[source]=graph_generator('runs/vendor/sam_road',self.config,graph)
        return self.generators[source]

    def load(self,patch,seed):
        generator=self.generator(patch['source']);np.random.seed(seed)
        x,y=patch['left'],patch['top']
        points,samples=generator.sample_patch(((x,y),(x+512,y+512)),rot_index=0)
        pairs,connected,valid=zip(*samples)
        target=supervision(self.graphs[patch['source']],patch)
        return dict(points=torch.tensor(points[None],dtype=torch.float32),pairs=torch.tensor(np.asarray(pairs)[None],dtype=torch.long),
                    connected=torch.tensor(np.asarray(connected)[None],dtype=torch.float32),valid=torch.tensor(np.asarray(valid)[None],dtype=torch.bool),
                    masks=torch.tensor(target[None],dtype=torch.float32))

    def cache_features(self,model,patch):
        file=self.cache/(patch['stem']+'.npy');image_file=self.root/'images'/(patch['stem']+'.png')
        image=np.array(Image.open(image_file).convert('RGB'))
        with torch.no_grad():
            rgb=torch.tensor(image[None],dtype=torch.float32,device='cuda')
            features=model.image_encoder((rgb.permute(0,3,1,2)-model.pixel_mean)/model.pixel_std)
        if not torch.isfinite(features).all():raise ValueError('Nonfinite frozen embedding')
        np.save(file,features.cpu().numpy(),allow_pickle=False)
        return {'stem':patch['stem'],'image_sha256':hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest(),
                'embedding_sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest(),'shape':list(features.shape),
                'channels_last':features.is_contiguous(memory_format=torch.channels_last),'stride':list(features.stride())}

    def feature(self,patch):
        # np.save preserves values, but not the encoder's channel-last strides.
        # Restore the layout so the author's decoder uses the same CUDA kernels.
        return torch.from_numpy(np.load(self.cache/(patch['stem']+'.npy'),allow_pickle=False)).to('cuda',memory_format=torch.channels_last)


def heads(model,features,batch):
    masks=model.map_decoder(features).permute(0,2,3,1)
    points=batch['points'].to('cuda');pairs=batch['pairs'].to('cuda');valid=batch['valid'].to('cuda')
    sampled=model.bilinear_sampler(features,points)
    topology,_=model.topo_net(points,sampled,pairs,valid)
    return masks,topology
