"""All-matched-node connectivity audit and verification against 128 controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString
from shapely.strtree import STRtree

from component_damage_audit import ConnectivityDamageCounter
from functional_graph_diagnostics import pixel_edge_universe


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-support',action='store_true')
    args=parser.parse_args()
    started=time.monotonic()
    base=Path('experiments/results/2026-12-07')
    output=Path('experiments/results/2026-12-08/component_damage_with_support' if args.with_support else 'experiments/results/2026-12-08/component_damage')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Existing exact connectivity audit must not be overwritten')
    def read(file):
        with file.open(newline='',encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    rows=read(base/'tolerance_fit/per_candidate.csv')
    scores=read(base/'tolerance_models/oof_predictions.csv')
    paths=[json.loads(s) for s in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    assert len(rows)==len(scores)==len(paths)==2636
    meta={r['source']:r for r in json.loads((base/'tolerance_fit/summary.json').read_text())['records']}
    prior={r['source']:r for r in json.loads(Path('experiments/results/2026-12-08/control_coverage/full128/summary.json').read_text())['records']}
    records=[]
    for source_index,source in enumerate(sorted(meta)):
        if time.monotonic()-started>600:
            break
        begin=time.monotonic()
        indices=[i for i,r in enumerate(rows) if r['source']==source and r['predicted_connected']=='0']
        chosen={name:sorted(indices,key=lambda i:(-float(scores[i][name]),i))[:20] for name in ('strict_binary','ternary_route')}
        union=sorted(set(i for group in chosen.values() for i in group))
        positions={i:j for j,i in enumerate(union)}
        probability=np.load(Path('runs/graph_corridor_candidates')/(source+'.npy'),allow_pickle=False)
        mask=probability>=.7
        h,w=mask.shape;oh,ow=meta[source]['original_hw'];scale=np.array([oh*.3/h,ow*.3/w])
        foreground=np.flatnonzero(mask)
        if not len(foreground):
            raise ValueError('No baseline matching population for '+source)
        universe=pixel_edge_universe(mask,[paths[i]['path_grid_rc'] for i in union],scale)
        edges=universe['base_edges']
        u,v=universe['u'][edges],universe['v'][edges]
        baseline=csr_matrix((np.ones(2*len(u)),(np.concatenate([u,v]),np.concatenate([v,u]))),shape=(universe['count'],universe['count']))
        component_count,base_labels=connected_components(baseline,directed=False)
        graph=json.loads((Path('data/wildroad_train/graphs_json')/(source+'.json')).read_text())
        nodes=np.asarray(graph['nodes'])*.3;gt_edges=np.asarray(graph['edges'],dtype=int)
        truth=csr_matrix((np.ones(2*len(gt_edges)),(np.concatenate([gt_edges[:,0],gt_edges[:,1]]),np.concatenate([gt_edges[:,1],gt_edges[:,0]]))),shape=(len(nodes),len(nodes)))
        _,gt_labels=connected_components(truth,directed=False)
        degree=np.bincount(gt_edges.ravel(),minlength=len(nodes))
        distance,nearest=cKDTree(np.column_stack(np.divmod(foreground,w))*scale).query(nodes)
        inside=(nodes[:,0]>=0)&(nodes[:,0]<oh*.3)&(nodes[:,1]>=0)&(nodes[:,1]<ow*.3)
        valid=np.flatnonzero((distance<=4)&inside&(degree>0))
        matched_vertex=universe['mapping'][foreground[nearest]]
        matched_component=base_labels[matched_vertex]
        cells={}
        for node in valid:
            cells.setdefault((int(matched_component[node]),int(gt_labels[node])),int(node))
        representatives=np.array(list(cells.values()),dtype=int)
        sampled=np.array(prior[source]['original_control_nodes'],dtype=int)
        assert set(sampled)<=set(valid)
        def counter(population):
            return ConnectivityDamageCounter(component_count,matched_component[population],gt_labels[population],population)
        full_initial=counter(valid)
        baseline_wrong=sum((total*total-sum(n*n for n in labels.values()))//2
                           for total,labels in zip(full_initial.total,full_initial.labels))
        label_counts={}
        for labels in full_initial.labels:
            for label,number in labels.items():
                label_counts[label]=label_counts.get(label,0)+number
        reference_cross=(len(valid)*len(valid)-sum(n*n for n in label_counts.values()))//2
        unsupported4=np.zeros(universe['count'],dtype=bool)
        unsupported8=unsupported4.copy()
        path_vertices=[universe['mapping'][np.asarray(paths[i]['path_grid_rc'])[:,0]*w+np.asarray(paths[i]['path_grid_rc'])[:,1]] for i in union]
        if args.with_support:
            new_ids=np.flatnonzero(~mask.ravel()[universe['vertices']])
            coordinates=np.column_stack(np.divmod(universe['vertices'][new_ids],w))*scale
            points=shapely.points(coordinates[:,::-1])
            lines=np.array([LineString(nodes[[a,b]][:,::-1]) for a,b in gt_edges],dtype=object)
            tree=STRtree(lines)
            nearest_lines=tree.nearest(points)
            support_distance=shapely.distance(points,lines[nearest_lines])
            unsupported4[new_ids]=support_distance>4
            unsupported8[new_ids]=support_distance>8
        cases={}
        for model in chosen:
            conditions=[]
            for case_index,threshold in enumerate((1.,.7,.5,.3,0.)):
                full,sample,compact=counter(valid),counter(sampled),counter(representatives)
                accepted=[i for i in chosen[model] if float(scores[i][model])>threshold]
                events=[]
                for index in accepted:
                    before=full.new_pairs;witness=None
                    for edge in universe['candidate_edges'][positions[index]]:
                        first,last=int(base_labels[universe['u'][edge]]),int(base_labels[universe['v'][edge]])
                        added,example=full.link(first,last)
                        sample.link(first,last);compact.link(first,last)
                        if added and witness is None:
                            witness=example
                        assert bool(full.new_pairs)==bool(compact.new_pairs)
                    if full.new_pairs>before:
                        a,b=witness
                        assert gt_labels[a]!=gt_labels[b] and matched_component[a]!=matched_component[b]
                        assert full.find(matched_component[a])==full.find(matched_component[b])
                        events.append({'candidate_row':index,'new_pairs':full.new_pairs-before,'witness_gt_nodes':[a,b]})
                expected=prior[source]['conditions'][model][case_index]['new_false_reachable_pairs']
                assert sample.new_pairs==expected,(source,model,threshold,sample.new_pairs,expected)
                assert full.new_pairs>=sample.new_pairs
                added_vertices=np.unique(np.concatenate([path_vertices[positions[i]] for i in accepted])) if accepted else np.array([],dtype=int)
                added_vertices=added_vertices[~mask.ravel()[universe['vertices'][added_vertices]]]
                condition={'threshold':threshold,'accepted':len(accepted),'all_matched_new_pairs':full.new_pairs,
                                   'sample128_new_pairs':sample.new_pairs,'representative_existence_matches':bool(full.new_pairs)==bool(compact.new_pairs),
                                   'events':events}
                if args.with_support:
                    condition.update({'added_unique_vertices':len(added_vertices),'unsupported4_added_vertices':int(unsupported4[added_vertices].sum()),
                                      'unsupported8_added_vertices':int(unsupported8[added_vertices].sum())})
                    assert condition['unsupported8_added_vertices']<=condition['unsupported4_added_vertices']<=condition['added_unique_vertices']
                conditions.append(condition)
            cases[model]=conditions
        record={'source':source,'gt_nodes':len(nodes),'matched_gt_nodes':len(valid),'unique_matched_vertices':len(np.unique(matched_vertex[valid])),
                'baseline_vertices':universe['count'],'contracted_components':int(component_count),'representative_cells':len(representatives),
                'baseline_existing_cross_gt_pairs':int(baseline_wrong),'conditions':cases,'seconds':time.monotonic()-begin,
                'reference_cross_gt_pairs':int(reference_cross),'possible_new_cross_gt_pairs':int(reference_cross-baseline_wrong),
                'gt_matched_fraction':len(valid)/len(nodes),
                'all_sample128_counts_match':True}
        if args.with_support:
            original=json.loads(Path('experiments/results/2026-12-08/component_damage/summary.json').read_text())
            first=next(r for r in original['records'] if r['source']==source)
            for name in cases:
                for old,new in zip(first['conditions'][name],cases[name]):
                    assert old['all_matched_new_pairs']==new['all_matched_new_pairs']
        records.append(record)
        (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
        print(json.dumps({'source':source,'matched':len(valid),'representatives':len(representatives),'seconds':record['seconds'],
                          'final':{name:cases[name][-1]['all_matched_new_pairs'] for name in cases}}),flush=True)
        if source_index==2 and any(r['seconds']>30 for r in records):
            break
    report={'scope':'Exact new cross-GT-component connectivity for fixed all-matched population; not shortening or whole-network truth',
            'planned_sources':14,'processed_sources':len(records),'records':records,'wall_seconds':time.monotonic()-started,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_component_damage_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'processed':len(records),'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':
    main()
