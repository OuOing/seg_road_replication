"""Rectangle clipping that retains original node and original edge identity."""
import numpy as np
from shapely.geometry import LineString,Point,box


def clip_reference_graph(graph,bounds):
    """bounds = (row_min, col_min, row_max, col_max); coordinates stay global."""
    r0,c0,r1,c1=map(float,bounds)
    if not r0<r1 or not c0<c1:raise ValueError('Expected positive rectangle')
    rectangle=box(c0,r0,c1,r1)
    points=np.asarray(graph['nodes'],dtype=float)
    node_map={};nodes=[];identities=[];edges=[]
    def add(identity,xy):
        if identity not in node_map:
            node_map[identity]=len(nodes);nodes.append([float(xy[1]),float(xy[0])]);identities.append(identity)
        return node_map[identity]
    for index,(first,last) in enumerate(graph['edges']):
        line=LineString(points[[first,last],::-1])
        if line.length<=0:raise ValueError('Zero-length original edge')
        piece=line.intersection(rectangle)
        if piece.is_empty or piece.geom_type=='Point':continue
        if piece.geom_type!='LineString':raise ValueError('A straight edge must clip to at most one line')
        ends=[piece.coords[0],piece.coords[-1]];ids=[]
        for xy in ends:
            fraction=line.project(Point(xy),normalized=True)
            identity=('node',int(first)) if fraction<=1e-10 else ('node',int(last)) if fraction>=1-1e-10 else ('edge',index,round(fraction,12))
            ids.append(add(identity,xy))
        if ids[0]!=ids[1]:edges.append(ids)
    return {'nodes':nodes,'edges':edges,'identities':[list(i) for i in identities],
            'coordinate_order':'row,column','bounds_rc':list(bounds)}
