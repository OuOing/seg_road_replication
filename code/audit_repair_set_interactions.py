"""Exact cross-component single/pair/set audit on the frozen fitting cohort."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from component_damage_audit import ConnectivityDamageCounter
from functional_graph_diagnostics import pixel_edge_universe


def minimal_damaging_subset(candidates,count_damage):
    remaining=list(candidates)
    if not count_damage(remaining):return []
    for candidate in reversed(candidates):
        trial=[i for i in remaining if i!=candidate]
        if count_damage(trial):remaining=trial
    if not all(count_damage([i for i in remaining if i!=candidate])==0 for candidate in remaining):
        raise AssertionError('Deletion witness is not inclusion-minimal')
    return remaining


def main():
    started=time.monotonic();base=Path('experiments/results/2026-12-07')
    out=Path('experiments/results/2026-12-08/repair_set_interactions');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing interaction audit')
    def read(path):
        with path.open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))
    rows=read(base/'tolerance_fit/per_candidate.csv');scores=read(base/'tolerance_models/oof_predictions.csv')
    paths=[json.loads(s) for s in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    meta={r['source']:r for r in json.loads((base/'tolerance_fit/summary.json').read_text())['records']}
    exact={r['source']:r for r in json.loads(Path('experiments/results/2026-12-08/component_damage/summary.json').read_text())['records']}
    records=[]
    for source in sorted(meta):
        if time.monotonic()-started>120:break
        eligible=[i for i,r in enumerate(rows) if r['source']==source and r['predicted_connected']=='0']
        chosen={name:sorted(eligible,key=lambda i:(-float(scores[i][name]),i))[:20] for name in ('strict_binary','ternary_route')}
        union=sorted(set(i for group in chosen.values() for i in group));positions={i:j for j,i in enumerate(union)}
        probability=np.load(f'runs/graph_corridor_candidates/{source}.npy');mask=probability>=.7;h,w=mask.shape
        oh,ow=meta[source]['original_hw'];scale=np.array([oh*.3/h,ow*.3/w]);foreground=np.flatnonzero(mask)
        universe=pixel_edge_universe(mask,[paths[i]['path_grid_rc'] for i in union],scale)
        u,v=universe['u'][universe['base_edges']],universe['v'][universe['base_edges']]
        baseline=csr_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(universe['count'],universe['count']))
        count,labels=connected_components(baseline,directed=False)
        truth=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());nodes=np.array(truth['nodes'])*.3;edges=np.array(truth['edges'])
        reference=csr_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(nodes),len(nodes)))
        _,gt_labels=connected_components(reference,directed=False)
        distance,nearest=cKDTree(np.column_stack(np.divmod(foreground,w))*scale).query(nodes)
        degree=np.bincount(edges.ravel(),minlength=len(nodes));inside=(nodes[:,0]>=0)&(nodes[:,0]<oh*.3)&(nodes[:,1]>=0)&(nodes[:,1]<ow*.3)
        valid=np.flatnonzero((distance<=4)&inside&(degree>0));matched=labels[universe['mapping'][foreground[nearest[valid]]]]
        cache={}
        def evaluate(candidates):
            key=tuple(sorted(candidates))
            if key not in cache:
                counter=ConnectivityDamageCounter(count,matched,gt_labels[valid],valid.tolist());witness=None
                for candidate in key:
                    for edge in universe['candidate_edges'][positions[candidate]]:
                        _,example=counter.link(labels[universe['u'][edge]],labels[universe['v'][edge]])
                        if witness is None and example is not None:witness=example
                cache[key]={'new_pairs':counter.new_pairs,'witness_gt_nodes':list(witness) if witness is not None else None}
            return cache[key]
        conditions={}
        for name,candidates in chosen.items():
            # Fixed threshold zero: exclude exact zero scores consistently.
            candidates=[i for i in candidates if float(scores[i][name])>0]
            full=evaluate(candidates)
            assert full['new_pairs']==exact[source]['conditions'][name][-1]['all_matched_new_pairs']
            singles=[{'candidate_row':i,'score':float(scores[i][name]),**evaluate([i])} for i in candidates]
            individual={r['candidate_row']:r['new_pairs'] for r in singles}
            pure=[];superadditive=[];evaluated_pairs=0
            if full['new_pairs']:
                for a,b in itertools.combinations(candidates,2):
                    result=evaluate([a,b]);evaluated_pairs+=1
                    if result['new_pairs']>individual[a]+individual[b]:
                        entry={'candidate_rows':[a,b],'single_counts':[individual[a],individual[b]],**result}
                        superadditive.append(entry)
                        if individual[a]==individual[b]==0:pure.append(entry)
            minimum=minimal_damaging_subset(candidates,lambda group:evaluate(group)['new_pairs']) if full['new_pairs'] else []
            conditions[name]={'accepted_candidates':len(candidates),'full_set':full,'singles':singles,
                              'possible_pairs':len(candidates)*(len(candidates)-1)//2,'evaluated_pairs':evaluated_pairs,
                              'zero_pairs_deduced_by_monotonicity':len(candidates)*(len(candidates)-1)//2 if not full['new_pairs'] else 0,
                              'zero_zero_positive_pairs':pure,'superadditive_pairs':superadditive,
                              'inclusion_minimal_witness_rows':minimum,'inclusion_minimal_result':evaluate(minimum),
                              'all_single_deletions_zero':True if minimum else None}
        records.append({'source':source,'matched_gt_nodes':len(valid),'conditions':conditions,'cached_subsets':len(cache)})
        (out/'progress.json').write_text(json.dumps({'records':records},indent=2))
        print(json.dumps({'source':source,'pure_pairs':{name:len(c['zero_zero_positive_pairs']) for name,c in conditions.items()},
                          'minimal_sizes':{name:len(c['inclusion_minimal_witness_rows']) for name,c in conditions.items()}}),flush=True)
    (out/'summary.json').write_text(json.dumps({'scope':'Fitting-only exact new cross-GT-component connectivity; no within-component or whole-road safety claim',
           'planned_sources':14,'processed_sources':len(records),'records':records,'wall_seconds':time.monotonic()-started,
           'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_repair_set_interaction_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()},indent=2))


if __name__=='__main__':main()
