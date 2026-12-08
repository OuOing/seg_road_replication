"""Fixed-query label sensitivity to geometry-preserving GT edge refinement."""
import ast
from collections import defaultdict
import heapq
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import scipy

from graph_corridor import GraphCorridorReference
from samroad_domain_data import DomainData,author_graph_helpers,dependency_paths


def length_bounded_targets(graph,source,targets,radius):
    points=graph.vs['point'];best={int(source):0.};queue=[(0.,int(source))];reached=set()
    while queue:
        distance,node=heapq.heappop(queue)
        if distance>best[node]+1e-9:continue
        if node in targets:reached.add(node);continue
        for neighbor in graph.neighbors(node):
            value=distance+float(np.linalg.norm(np.asarray(points[node])-points[neighbor]))
            if value<=radius+1e-9 and value<best.get(neighbor,np.inf)-1e-9:
                best[neighbor]=value;heapq.heappush(queue,(value,neighbor))
    return reached


def audited_generator(root,config,graph):
    dependency_paths()
    import rtree
    namespace=dict(np=np,scipy=scipy,rtree=rtree,graph_utils=author_graph_helpers(root))
    tree=ast.parse((Path(root)/'dataset.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GraphLabelGenerator')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_patch')
    index=max(i for i,n in enumerate(method.body) if isinstance(n,ast.Return))
    method.body[index:index]=ast.parse('self.audit_vertex_ids=nmsed_indices.copy()').body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(Path(root)/'dataset.py'),'exec'),namespace)
    return namespace['GraphLabelGenerator'](config,graph,lambda points:points[:,::-1]*.3/(500/512))


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/gt_sampling_density');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing GT density audit')
    config=SimpleNamespace(TOPO_SAMPLE_NUM=512,MAX_NEIGHBOR_QUERIES=16,ROAD_NMS_RADIUS=16,NEIGHBOR_RADIUS=64,PATCH_SIZE=512)
    data=DomainData(config,'runs/samroad_gt_sampling_density');selection=[p for p in data.patches if p['role']=='backbone_select']
    helpers=author_graph_helpers('runs/vendor/sam_road');records=[];examples=[]
    for source in sorted({p['source'] for p in selection}):
        begin=time.monotonic();raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text())
        generator=audited_generator('runs/vendor/sam_road',config,raw);base=generator.full_graph_subdivide
        refined=helpers.subdivide_graph(base,2)
        assert len(base.connected_components())==len(refined.connected_components())
        refined_reference=GraphCorridorReference({'nodes':(np.asarray(refined.vs['point'])[:,::-1]*(500/512)).tolist(),
                                                  'edges':[list(e.tuple) for e in refined.es]},scale=1)
        original_reference=GraphCorridorReference(raw,scale=.3)
        hop_matrix=np.zeros((2,2),dtype=int);length_matrix=hop_matrix.copy();length_replays=0;corridor_checks=0;corridor_disagreements=[]
        for index,patch in enumerate(selection):
            if patch['source']!=source:continue
            seed=20261208+1000000+index;batch=data.load(patch,seed);np.random.seed(seed)
            left,top=patch['left'],patch['top'];generator.audit_vertex_ids=None
            points,samples=generator.sample_patch(((left,top),(left+512,top+512)))
            np.testing.assert_array_equal(points.astype(np.float32),batch['points'][0].numpy())
            pairs,connected,valid=map(np.asarray,zip(*samples))
            np.testing.assert_array_equal(pairs,batch['pairs'][0].numpy());np.testing.assert_array_equal(connected,batch['connected'][0].numpy())
            np.testing.assert_array_equal(valid,batch['valid'][0].numpy())
            if not valid.any():continue
            mapping={tuple(map(int,pair)):bool(label) for pair,label in zip(pairs[valid],connected[valid])};by_source=defaultdict(dict)
            for (a,b),label in mapping.items():by_source[a][b]=label
            ids=generator.audit_vertex_ids;physical=(points[:,::-1]+[top,left])*(500/512)
            for a,neighbors in sorted(by_source.items()):
                if time.monotonic()-start>180:raise TimeoutError('Three-minute sampling-density budget')
                targets={int(ids[b]) for b in neighbors};source_id=int(ids[a])
                original_hops=helpers.bfs_with_conditions(base,source_id,targets,16)
                new_hops=helpers.bfs_with_conditions(refined,source_id,targets,16)
                original_length=length_bounded_targets(base,source_id,targets,64)
                new_length=length_bounded_targets(refined,source_id,targets,64)
                for b,label in sorted(neighbors.items()):
                    target=int(ids[b]);assert (target in original_hops)==label
                    refined_label=target in new_hops;assert not refined_label or label
                    hop_matrix[int(label),int(refined_label)]+=1
                    first=target in original_length;last=target in new_length
                    length_matrix[int(first),int(last)]+=1;length_replays+=1
                    assert first==last,'Geometry-preserving weighted query label changed'
                    if label!=refined_label and len(examples)<5:
                        examples.append({'source':source,'stem':patch['stem'],'local_points':[a,b],'gt_vertex_ids':[source_id,target],
                                         'endpoints_rc_m':physical[[a,b]].tolist(),'original_hop_label':label,'refined_hop_label':refined_label,
                                         'length_bounded_label':first})
                    if corridor_checks<50:
                        ends=physical[[a,b]];n=max(2,int(np.ceil(np.linalg.norm(ends[1]-ends[0])))+1);path=np.linspace(*ends,n)
                        for radius in (4.,8.):
                            old=original_reference.evaluate(path,radius)['graph_supported_proxy'];new=refined_reference.evaluate(path,radius)['graph_supported_proxy']
                            if bool(old)!=bool(new):corridor_disagreements.append({'stem':patch['stem'],'points':[a,b],'radius':radius,'old':bool(old),'new':bool(new)})
                        corridor_checks+=1
        record={'source':source,'base_vertices':base.vcount(),'refined_vertices':refined.vcount(),
                'hop_matrix_original_rows_refined_columns':hop_matrix.tolist(),'length_matrix_original_rows_refined_columns':length_matrix.tolist(),
                'unique_queries':length_replays,'corridor_query_checks':corridor_checks,'corridor_disagreements':corridor_disagreements,'seconds':time.monotonic()-begin}
        records.append(record);print(json.dumps(record),flush=True)
    (out/'summary.json').write_text(json.dumps({'scope':'Same fixed GT query IDs and context; diagnostic label dependence on annotation refinement',
                'source_count':len(records),'records':records,'examples':examples,
                'hop_matrix_original_rows_refined_columns':np.sum([r['hop_matrix_original_rows_refined_columns'] for r in records],axis=0).tolist(),
                'length_matrix_original_rows_refined_columns':np.sum([r['length_matrix_original_rows_refined_columns'] for r in records],axis=0).tolist(),
                'wall_seconds':time.monotonic()-start},indent=2))


if __name__=='__main__':main()
