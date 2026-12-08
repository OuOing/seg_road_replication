"""Node-first fixed matching with edge-specific projection fallback."""
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString,Point
from shapely.strtree import STRtree
import shapely


def split_edges(points,edges,requests):
    points=np.asarray(points,dtype=float);edges=np.asarray(edges,dtype=int).reshape(-1,2)
    output=points.tolist();mapping={};stops={}
    for edge,fraction in requests:
        edge=int(edge);fraction=float(np.clip(fraction,0,1));a,b=map(int,edges[edge])
        f=round(fraction,12);key=(edge,f)
        if key in mapping:continue
        if f<=1e-10:node=a
        elif f>=1-1e-10:node=b
        else:node=len(output);output.append((points[a]+f*(points[b]-points[a])).tolist());stops.setdefault(edge,[]).append((f,node))
        mapping[key]=node
    selected=[]
    for i,(a,b) in enumerate(edges):
        chain=[(0.,int(a)),*sorted(stops.get(i,[])),(1.,int(b))]
        selected.extend((first[1],last[1]) for first,last in zip(chain,chain[1:]) if first[1]!=last[1])
    return np.asarray(output,dtype=float),np.asarray(selected,dtype=int).reshape(-1,2),mapping


def node_first_edge_fallback(points,edges,targets,radius=4.):
    points=np.asarray(points,dtype=float);targets=np.asarray(targets,dtype=float)
    edges=np.asarray(sorted(set(tuple(sorted(map(int,e))) for e in edges)),dtype=int).reshape(-1,2)
    active=np.unique(edges.ravel())
    if not len(active):raise ValueError('No active original edge for matching')
    distance,nearest=cKDTree(points[active]).query(targets);old=np.flatnonzero(distance<=radius)
    missing=np.flatnonzero(distance>radius);lines=[LineString(points[[a,b]]) for a,b in edges]
    tree=STRtree(lines);requests=[];extras=[];ambiguous=0
    if len(missing):
        indices,dist=tree.query_nearest(shapely.points(targets[missing]),all_matches=True,return_distance=True)
        grouped={}
        for target,edge,d in zip(indices[0],indices[1],dist):grouped.setdefault(int(target),[]).append((int(edge),float(d)))
        for target,choices in sorted(grouped.items()):
            choices.sort();edge,d=choices[0]
            if d>radius:continue
            ambiguous+=len(choices)>1;fraction=float(lines[edge].project(Point(targets[missing[target]]),normalized=True))
            requests.append((edge,fraction));extras.append((int(missing[target]),edge,round(fraction,12),d))
    augmented,split,mapping=split_edges(points,edges,requests)
    target_indices=np.r_[old,np.asarray([r[0] for r in extras],dtype=int)]
    matched=np.r_[active[nearest[old]],np.asarray([mapping[(edge,f)] for _,edge,f,_ in extras],dtype=int)]
    offsets=np.r_[distance[old],np.asarray([r[3] for r in extras])]
    return augmented,split,target_indices,matched,offsets,{'old_control_count':len(old),'new_projected_controls':len(extras),
        'equidistant_edge_controls':int(ambiguous),'inserted_vertices':len(augmented)-len(points),
        'projection_requests':[{'target_index':a,'original_edge_index':edge,'fraction':f,'offset_m':d} for a,edge,f,d in extras]}
