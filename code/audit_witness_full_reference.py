import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import dijkstra
from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph


def main():
    root=Path('experiments/results/2026-12-11/bridge_witnesses');target=root/'full_reference.json'
    if target.exists():raise FileExistsError(target)
    witnesses=json.loads((root/'summary.json').read_text())['records'];rows=[]
    for r in witnesses:
        folder='samroad_fit_cohort' if r['cohort']=='development14' else 'alignment_roleout'
        meta=next(x for x in json.loads(Path(f'experiments/results/2026-12-08/{folder}/summary.json').read_text())['records'] if x['source']==r['source'])
        file=Path(f'data/wildroad_train/graphs_json/{r["source"]}.json');raw=json.loads(file.read_text());raw['nodes']=(np.asarray(raw['nodes'])*.3).tolist()
        h,w=meta['model_hw'];scale=np.asarray(meta['actual_gsd_yx']);clipped=clip_reference_graph(raw,[64*scale[0],64*scale[1],(h-64)*scale[0],(w-64)*scale[1]])
        identities=[clipped['identities'][i] for i in r['gt_control_ids']];assert all(x[0]=='node' for x in identities);a,b=[x[1] for x in identities]
        distance=float(dijkstra(weighted_graph(np.asarray(raw['nodes']),raw['edges']),directed=False,indices=a)[b]);finite=bool(np.isfinite(distance))
        equal=(r['reference_m'] is None and not finite) or (r['reference_m'] is not None and finite and np.isclose(distance,r['reference_m']))
        rows.append({'cohort':r['cohort'],'source':r['source'],'candidate':r['candidate'],'original_gt_controls':[a,b],'clipped_reference_m':r['reference_m'],
            'full_reference_m':distance if finite else None,'same_reference':bool(equal),'predicted_after_m':r['after_with_offsets_m'],
            'full_reference_shortening':max(0.,1-r['after_with_offsets_m']/distance) if finite and distance>0 else None,'gt_sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
    report={'scope':'Seven preselected post-hoc witnesses, full original annotation sensitivity; not legal-turn truth','records':rows,'all_same_reference':all(x['same_reference'] for x in rows),
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_witness_full_reference_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    target.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
