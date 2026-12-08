"""Export paired counts and a figure from the saved audit, without refitting."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('experiments/results/2026-12-08/component_damage_with_support')
    summary=json.loads((root/'summary.json').read_text())
    rows=[]
    for record in summary['records']:
        for model,conditions in record['conditions'].items():
            for condition in conditions:
                row={key:record[key] for key in ('source','gt_nodes','matched_gt_nodes','possible_new_cross_gt_pairs','baseline_existing_cross_gt_pairs')}
                row.update(model=model)
                row.update({key:value for key,value in condition.items() if key!='events'})
                row['eligible_pair_fraction']=(condition['all_matched_new_pairs']/record['possible_new_cross_gt_pairs']
                                               if record['possible_new_cross_gt_pairs'] else '')
                rows.append(row)
    with (root/'paired_counts.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    records=summary['records'];x=np.arange(len(records));width=.38
    fig,axes=plt.subplots(2,1,figsize=(11,6.4),sharex=True,layout='constrained')
    primary=[r['conditions']['ternary_route'][-1] for r in records]
    axes[0].bar(x-width/2,[r['sample128_new_pairs'] for r in primary],width,label='128 sampled controls')
    axes[0].bar(x+width/2,[r['all_matched_new_pairs'] for r in primary],width,label='All matched GT nodes')
    axes[0].set_ylabel('New cross-GT-component pairs');axes[0].legend()
    axes[0].set_title('Same 280 paths across 14 fit sources; threshold > 0. No refitting.')
    for i,r in enumerate(records):
        if not r['possible_new_cross_gt_pairs']:
            axes[0].annotate('N/A',(i,0),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    axes[1].bar(x,[r['added_unique_vertices'] for r in primary],label='All newly added vertices',color='#bac7d9')
    axes[1].bar(x,[r['unsupported4_added_vertices'] for r in primary],label='More than 4 m from annotation',color='#d18a4c')
    axes[1].set_ylabel('Unique new grid vertices');axes[1].legend()
    axes[1].set_xticks(x,[r['source'] for r in records],rotation=45,ha='right')
    axes[1].set_xlabel('Fit sources only. Geometry proxy; within-component shortcuts and unmatched roads remain outside the first panel.')
    fig.savefig(root/'matched_coverage.jpg',dpi=170);plt.close(fig)
    artifacts={}
    for folder in ('component_damage','component_damage_with_support'):
        for path in sorted(Path('experiments/results/2026-12-08',folder).iterdir()):
            if path.is_file() and path.name!='artifacts.json':
                raw=path.read_bytes()
                if path.suffix in ('.json','.csv'):raw=raw.replace(b'\r\n',b'\n')
                artifacts[str(path).replace('\\','/')]=hashlib.sha256(raw).hexdigest()
    (root/'artifacts.json').write_text(json.dumps({'hash_convention':'SHA256; UTF8 text normalized to LF','artifacts':artifacts},indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'sources':len(records),'artifacts':len(artifacts)}))


if __name__=='__main__':
    main()
