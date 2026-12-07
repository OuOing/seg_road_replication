"""Original-node-preserving corridor feasibility; not exact map-matching truth."""

import math

import networkx as nx
import numpy as np
from shapely.geometry import LineString,Point
from shapely.strtree import STRtree


class GraphCorridorReference:
    def __init__(self,graph,scale=.3):
        # Shapely uses x,y; raw annotations use row,column.
        self.points = np.asarray(graph['nodes'],dtype=float).reshape(-1,2)[:,::-1]*scale
        self.edges = graph['edges']
        self.lines = [LineString(self.points[[a,b]]) for a,b in self.edges]
        if any(line.length<=0 for line in self.lines):
            raise ValueError('Original edges must have positive length')
        self.tree = STRtree(self.lines)
        original = nx.Graph()
        original.add_nodes_from(range(len(self.points)))
        original.add_edges_from(self.edges)
        self.components = {node:i for i,nodes in enumerate(nx.connected_components(original)) for node in nodes}

    def endpoint_matches(self,point,radius):
        result = []
        for raw_index in self.tree.query(point,predicate='dwithin',distance=radius):
            index = int(raw_index)
            result.append((index,float(self.lines[index].project(point,normalized=True))))
        return result

    def evaluate(self,path_rc_m,radius=4.):
        path = np.asarray(path_rc_m,dtype=float)
        if path.ndim!=2 or path.shape[1]!=2 or len(path)<2 or not np.isfinite(path).all():
            raise ValueError('Expected at least two finite row,column meter points')
        if not math.isfinite(radius) or radius<=0:
            raise ValueError('Radius must be finite and positive')
        xy = path[:,::-1]
        proposal = LineString(xy)
        if proposal.length<=0:
            raise ValueError('Proposal must have positive length')
        samples = [Point(p) for p in xy]
        if self.lines:
            nearest = self.tree.nearest(samples)
            distances = np.array([p.distance(self.lines[int(i)]) for p,i in zip(samples,nearest)])
            support = float(np.mean(distances<=radius))
        else:
            support = 0.
        matches = [self.endpoint_matches(samples[0],radius),self.endpoint_matches(samples[-1],radius)]
        component_sets = [{self.components[self.edges[i][0]] for i,_ in group} for group in matches]
        globally_reachable = bool(component_sets[0]&component_sets[1])
        result = {'start_matched':bool(matches[0]),'end_matched':bool(matches[1]),
                  'global_reachable':globally_reachable,'geometry_support_fraction':support,
                  'corridor_feasible':False,'corridor_distance_m':None,
                  'graph_supported_proxy':False,'proposed_length_m':float(proposal.length)}
        if not all(matches) or not globally_reachable:
            return result
        corridor = proposal.buffer(radius)
        clipped = nx.Graph()
        roots = ('candidate_start','candidate_end')

        def node(index,fraction):
            a,b = self.edges[index]
            if fraction<=1e-10:
                return a
            if fraction>=1-1e-10:
                return b
            return ('edge',index,round(fraction,12))

        def pieces(geometry):
            if geometry.geom_type in ('LineString','Point'):
                yield geometry
            elif hasattr(geometry,'geoms'):
                for part in geometry.geoms:
                    yield from pieces(part)

        for raw_index in self.tree.query(corridor,predicate='intersects'):
            index = int(raw_index)
            line = self.lines[index]
            for piece in pieces(line.intersection(corridor)):
                coordinates = list(piece.coords)
                if not coordinates:
                    continue
                fractions = [float(line.project(Point(p),normalized=True)) for p in (coordinates[0],coordinates[-1])]
                low,high = min(fractions),max(fractions)
                stops = [low,high]
                attachments = []
                for root,group in zip(roots,matches):
                    for edge,fraction in group:
                        if edge==index and low-1e-10<=fraction<=high+1e-10:
                            fraction=max(low,min(high,fraction))
                            stops.append(fraction)
                            attachments.append((root,fraction))
                stops=sorted(set(stops))
                for fraction in stops:
                    clipped.add_node(node(index,fraction))
                for first,second in zip(stops,stops[1:]):
                    if node(index,first)!=node(index,second):
                        clipped.add_edge(node(index,first),node(index,second),weight=(second-first)*line.length)
                for root,fraction in attachments:
                    clipped.add_edge(root,node(index,fraction),weight=0.)
        if all(root in clipped for root in roots):
            try:
                distance = nx.shortest_path_length(clipped,*roots,weight='weight')
            except nx.NetworkXNoPath:
                distance = None
            if distance is not None:
                result.update({'corridor_feasible':True,'corridor_distance_m':float(distance),
                               'graph_supported_proxy':support>=.9})
        return result
