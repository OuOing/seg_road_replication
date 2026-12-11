from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Point

from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback
from fit_functional_oof import read
from graph_corridor import GraphCorridorReference


def main():
    start=time.monotonic();root=Path('experiments/results/2026-12-11');out=root/'baseline_component_identity';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing identity audit')
    cohorts={};saved=[]
    for role,folder in ((False,'single_bridge'),(True,'single_bridge_roleout')):
        rows=read(root/folder/'candidates.csv.gz');rows=[r for r in rows if r['label4']=='1'];current=[]
        manifest=json.loads(Path('experiments/results/2026-12-08/alignment_roleout/summary.json' if role else 'experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())
        for meta in manifest['records']:
            if time.monotonic()-start>120:raise TimeoutError('Two-minute identity audit budget')
            source=meta['source'];items=[r for r in rows if r['source']==source]
            if not items:continue
            file=Path(f'runs/alignment_roleout/{source}/baseline.npz' if role else f'runs/samroad_fit_cohort/{source}/prediction.npz');assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==meta['baseline_sha256' if role else 'cache_sha256']
            with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(meta['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
            raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist();h,w=meta['model_hw'];scale=np.asarray(meta['actual_gsd_yx'])
            truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(h-64)*scale[0],(w-64)*scale[1]]);reference=GraphCorridorReference(truth,scale=1);original=np.asarray([i for i,v in enumerate(truth['identities']) if v[0]=='node'])
            points,edges,ids,matched,offsets,_=node_first_edge_fallback(points,edges,np.asarray(truth['nodes'])[original]);controls=original[ids];_,component=connected_components(weighted_graph(points,edges),directed=False)
            hist={}
            for control,vertex in zip(controls,matched):hist.setdefault(int(component[vertex]),Counter())[reference.components[int(control)]]+=1
            for row in items:
                a,b=int(row['first']),int(row['last']);ca,cb=int(component[a]),int(component[b]);assert ca!=cb
                left,right=hist.get(ca,Counter()),hist.get(cb,Counter());end_matches=[reference.endpoint_matches(Point(p[::-1]),4) for p in points[[a,b]]]
                end_components=[{reference.components[reference.edges[i][0]] for i,f in m} for m in end_matches];common=end_components[0]&end_components[1];assert common
                added=sum(left.values())*sum(right.values())-sum(n*right.get(k,0) for k,n in left.items());assert added==int(row['new_false_reachable_pairs'])
                prior_wrong=sum((sum(c.values())**2-sum(v*v for v in c.values()))//2 for c in (left,right))
                item={'cohort':'roleout11' if role else 'development14','source':source,'first':a,'last':b,'observable':row['observable']=='True','new_wrong_pairs':added,
                    'start_control_gt_components':len(left),'end_control_gt_components':len(right),'has_mixed_base_component':len(left)>1 or len(right)>1,
                    'baseline_wrong_pairs_in_two_components':prior_wrong,'common_path_gt_components':sorted(common),'nonproxy_controls':sum(v for c in (left,right) for k,v in c.items() if k not in common),
                    'start_component_gt_histogram':dict(left),'end_component_gt_histogram':dict(right)}
                current.append(item);saved.append(item)
        cohorts['roleout11' if role else 'development14']={'path_positive_candidates':len(current),'with_mixed_base_component':sum(r['has_mixed_base_component'] for r in current),
            'new_wrong_reachability_candidates':sum(r['new_wrong_pairs']>0 for r in current),
            'wrong_reach_with_preexisting_mixture':sum(r['new_wrong_pairs']>0 and r['has_mixed_base_component'] for r in current),
            'wrong_reach_with_nonproxy_controls':sum(r['new_wrong_pairs']>0 and r['nonproxy_controls']>0 for r in current),
            'empty_control_sides':sum(r['start_control_gt_components']==0 or r['end_control_gt_components']==0 for r in current)}
    (out/'candidates.json').write_text(json.dumps(saved,indent=2));report={'scope':'GT-dependent post-hoc explanation only; none of these features may enter deployment predictors','cohorts':cohorts,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_baseline_component_identity_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
