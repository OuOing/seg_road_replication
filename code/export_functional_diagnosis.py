"""Replay numeric maps and expose the conjunction missing from functional labels."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

from fit_functional_oof import read


def main():
    root=Path('experiments/results/2026-12-11');out=root/'functional_diagnosis';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing functional diagnosis')
    result={}
    for name,folder in (('development14','single_bridge'),('roleout11','single_bridge_roleout')):
        rows=read(root/folder/'candidates.csv.gz');observed=[r for r in rows if r['observable']=='True']
        functional=[r for r in observed if r['beneficial_strict']=='1'];joint=[r for r in functional if r['label4']=='1'];supported=[r for r in observed if r['label4']=='1']
        sources=sorted({r['source'] for r in rows});per={s:{'all':sum(r['source']==s for r in rows),'observed':sum(r['source']==s for r in observed),
            'functional':sum(r['source']==s for r in functional),'joint':sum(r['source']==s for r in joint)} for s in sources}
        result[name]={'all':len(rows),'observed':len(observed),'functional_positive':len(functional),'functional_positive_rate_observed':len(functional)/len(observed),
            'functional_but_not_path_supported':len(functional)-len(joint),'joint_positive':len(joint),'joint_positive_sources':sum(v['joint']>0 for v in per.values()),
            'path_positive_observed':len(supported),'path_positive_wrong_reachable':sum(int(r['new_false_reachable_pairs'])>0 for r in supported),
            'path_positive_shortening':sum(float(r['maximum_shortening_loss'])>1e-8 for r in supported),
            'path_positive_no_recovery':sum(int(r['recovered_positive_pairs'])==0 for r in supported),'sources':per}
    oof=json.loads((root/'functional_oof/summary.json').read_text());rows=read(root/'functional_roleout/predictions_features.csv.gz');names=oof['feature_names'];x=np.asarray([[float(r[n]) for n in names] for r in rows]);parameters=json.loads((root/'functional_roleout/models_numeric.json').read_text());errors={}
    for name,m in parameters.items():
        p=expit(((x[:,m['columns']]-np.asarray(m['mean']))/np.asarray(m['scale']))@np.asarray(m['coefficient'])+m['intercept']);error=float(np.max(np.abs(p-np.asarray([float(r[name]) for r in rows]))));assert error<1e-12;errors[name]=error
    report={'scope':'Post-hoc label conjunction and numeric replay; no refitting, threshold choice or new independent evaluation','cohorts':result,'numeric_model_replay_max_error':errors}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
