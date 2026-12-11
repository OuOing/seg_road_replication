import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np
from shapely.geometry import Point

from clip_reference_graph import clip_reference_graph
from fit_functional_oof import read
from graph_corridor import GraphCorridorReference


class NearestEndpointReference(GraphCorridorReference):
    def endpoint_matches(self,point,radius):
        candidates=super().endpoint_matches(point,radius)
        return [min(candidates,key=lambda item:(self.lines[item[0]].distance(point),item[0],item[1]))] if candidates else []


def main():
    start=time.monotonic();root=Path('experiments/results/2026-12-11');out=root/'endpoint_ambiguity';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing endpoint audit')
    results={};saved=[]
    for role,folder in ((False,'single_bridge'),(True,'single_bridge_roleout')):
        candidates=[r for r in read(root/folder/'candidates.csv.gz') if r['label4']=='1'];assert len(candidates)==(19 if role else 78)
        manifest=json.loads(Path('experiments/results/2026-12-08/alignment_roleout/summary.json' if role else 'experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())
        rows=[]
        for meta in manifest['records']:
            if time.monotonic()-start>120:raise TimeoutError('Two-minute endpoint audit budget')
            source=meta['source'];current=[r for r in candidates if r['source']==source]
            if not current:continue
            cache=Path(f'runs/alignment_roleout/{source}/baseline.npz' if role else f'runs/samroad_fit_cohort/{source}/prediction.npz')
            assert hashlib.file_digest(cache.open('rb'),'sha256').hexdigest()==meta['baseline_sha256' if role else 'cache_sha256']
            with np.load(cache,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(meta['actual_gsd_yx'])
            raw=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist();h,w=meta['model_hw'];scale=np.asarray(meta['actual_gsd_yx'])
            truth=clip_reference_graph(raw,[64*scale[0],64*scale[1],(h-64)*scale[0],(w-64)*scale[1]]);reference=GraphCorridorReference(truth,scale=1)
            nearest=NearestEndpointReference.__new__(NearestEndpointReference);nearest.__dict__.update(reference.__dict__)
            for row in current:
                a,b=int(row['first']),int(row['last']);ends=points[[a,b]];length=float(np.linalg.norm(ends[1]-ends[0]));path=np.linspace(*ends,max(2,int(np.ceil(length))+1))
                original=reference.evaluate(path,4);assert original['graph_supported_proxy'];restricted=nearest.evaluate(path,4)
                matches=[reference.endpoint_matches(Point(p[::-1]),4) for p in ends];components=[{reference.components[reference.edges[i][0]] for i,f in m} for m in matches]
                item={'cohort':'roleout11' if role else 'development14','source':source,'first':a,'last':b,'observable':row['observable']=='True',
                    'functional_positive':int(row['beneficial_strict']) if row['beneficial_strict'] else None,'new_wrong_pairs':int(row['new_false_reachable_pairs']),
                    'maximum_shortening_loss':float(row['maximum_shortening_loss']),'start_edges':len(matches[0]),'end_edges':len(matches[1]),
                    'start_gt_components':len(components[0]),'end_gt_components':len(components[1]),'common_gt_components':len(components[0]&components[1]),
                    'nearest_only_supported':bool(restricted['graph_supported_proxy'])}
                rows.append(item);saved.append(item)
        results['roleout11' if role else 'development14']={'original_positive':len(rows),'nearest_only_positive':sum(r['nearest_only_supported'] for r in rows),
            'multiple_edge_endpoints':sum(r['start_edges']>1 or r['end_edges']>1 for r in rows),
            'multiple_component_endpoints':sum(r['start_gt_components']>1 or r['end_gt_components']>1 for r in rows),
            'path_supported_harm':sum(r['observable'] and r['functional_positive']==0 for r in rows),
            'supported_harm_surviving_nearest':sum(r['observable'] and r['functional_positive']==0 and r['nearest_only_supported'] for r in rows),
            'wrong_reach_candidates':sum(r['new_wrong_pairs']>0 for r in rows),'wrong_reach_surviving_nearest':sum(r['new_wrong_pairs']>0 and r['nearest_only_supported'] for r in rows)}
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(saved[0]));writer.writeheader();writer.writerows(saved)
    (out/'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0));report={'scope':'Post-hoc endpoint-assignment sensitivity, original labels retained; no new ground truth','cohorts':results,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_endpoint_ambiguity_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
