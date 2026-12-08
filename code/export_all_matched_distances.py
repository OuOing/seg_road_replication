"""Replay paired coverage/endpoint-definition summaries; no inference or fitting."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('experiments/results/2026-12-08/all_matched_distances')
    full=json.loads((root/'full14/summary.json').read_text())
    attached=json.loads((root/'endpoint_connectors/summary.json').read_text())
    sampled=json.loads(Path('experiments/results/2026-12-08/control_coverage/full128/summary.json').read_text())
    old={r['source']:r for r in sampled['records']};sensitivity={r['source']:r for r in attached['records']}
    rows=[]
    for record in full['records']:
        source=record['source'];other=sensitivity[source]
        for name,cases in record['conditions'].items():
            for i,case in enumerate(cases):
                new=other['conditions'][name][i]
                assert all(case[key]==new[key] for key in case)
                row={'source':source,'model':name,'threshold':case['threshold'],'accepted':case['accepted'],'controls':record['controls'],
                     'positive_pairs':case['positive_pairs'],'negative_pairs':case['negative_pairs'],
                     'sample128_maximum_loss':old[source]['conditions'][name][i]['maximum_loss'],
                     'all_matched_maximum_loss':case['maximum_loss'],'all_matched_maximum_shortening':case['maximum_shortening_loss'],
                     'with_endpoint_cost_maximum_loss':new['with_endpoint_connectors']['maximum_loss'],
                     'with_endpoint_cost_maximum_shortening':new['with_endpoint_connectors']['maximum_shortening_loss'],
                     'new_false_reachable_pairs':case['new_false_reachable_pairs'],'recovered_positive_pairs':case['recovered_positive_pairs']}
                rows.append(row)
    with (root/'paired_counts.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    selected=[r for r in rows if r['model']=='ternary_route' and r['threshold']==0]
    x=np.arange(len(selected));width=.25
    fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
    for delta,key,label in ((-width,'sample128_maximum_loss','128 sampled controls'),(0,'all_matched_maximum_loss','All matched GT controls'),
                            (width,'with_endpoint_cost_maximum_loss','All matched + fixed endpoint cost')):
        ax.bar(x+delta,[r[key] for r in selected],width,label=label)
    ax.set_xticks(x,[r['source'] for r in selected],rotation=45,ha='right');ax.set_ylim(0,1.12)
    ax.set_ylabel('Maximum additional loss (cross-component = 1)');ax.legend(loc='upper left',fontsize=8)
    ax.set_title('Same 280 added paths; matching coverage and distance definition differ')
    ax.set_xlabel('Fit cohort only. Endpoint-cost sensitivity is post hoc and is not a safety bound.')
    fig.savefig(root/'coverage_and_endpoint_cost.jpg',dpi=170);plt.close(fig)
    artifacts={}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name!='artifacts.json':
            content=path.read_bytes()
            if path.suffix in ('.json','.csv'):content=content.replace(b'\r\n',b'\n')
            artifacts[str(path).replace('\\','/')]=hashlib.sha256(content).hexdigest()
    (root/'artifacts.json').write_text(json.dumps({'hash_convention':'SHA256; UTF8 text normalized to LF','artifacts':artifacts},indent=2)+'\n')
    print(json.dumps({'sources':len(selected),'rows':len(rows),'raw_affected':sum(r['all_matched_maximum_loss']>0 for r in selected),
                      'endpoint_cost_affected':sum(r['with_endpoint_cost_maximum_loss']>0 for r in selected)}))


if __name__=='__main__':main()
