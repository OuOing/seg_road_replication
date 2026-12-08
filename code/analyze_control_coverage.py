"""Audit nested control prefixes and plot paired coverage diagnostics."""

import csv
import json
import os
from pathlib import Path

import numpy as np


def main():
    base=Path('experiments/results/2026-12-08')
    old={r['source']:r for r in json.loads((base/'functional_damage/summary.json').read_text())['records']}
    root=base/'control_coverage'
    new=json.loads((root/'full128/summary.json').read_text())
    assert new['processed_sources']==14
    paired=[]
    for r in new['records']:
        before=old[r['source']]
        assert r['original_control_nodes'][:32]==before['original_control_nodes']
        assert r['independent_prefix_distances_verified']==[32,64]
        for model in ('strict_binary','ternary_route'):
            for a,b in zip(before['conditions'][model],r['conditions'][model]):
                assert a['threshold']==b['threshold'] and a['accepted']==b['accepted']
                assert b['maximum_loss']+1e-8>=a['maximum_loss']
                paired.append({'source':r['source'],'model':model,'threshold':a['threshold'],'accepted':a['accepted'],
                               'loss32':a['maximum_loss'],'loss128':b['maximum_loss'],
                               'new_cross_component_pairs32':a['new_false_reachable_pairs'],
                               'new_cross_component_pairs128':b['new_false_reachable_pairs'],
                               'positive_pairs32':a['positive_pairs'],'positive_pairs128':b['positive_pairs'],
                               'recovered32':a['recovered_positive_pairs'],'recovered128':b['recovered_positive_pairs']})
    for n in (32,64,128):
        first=json.loads((root/str(n)/'summary.json').read_text())
        for r in first['records']:
            full=next(v for v in new['records'] if v['source']==r['source'])
            assert full['original_control_nodes'][:n]==r['original_control_nodes']
            if n==32:
                assert r['conditions']==old[r['source']]['conditions']
            if n==128:
                assert r['conditions']==full['conditions']
    with (root/'paired_conditions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    aggregate=[]
    for threshold in (1.,.7,.5,.3,0.):
        group=[r for r in paired if r['model']=='ternary_route' and r['threshold']==threshold]
        aggregate.append({'threshold':threshold,'accepted':sum(r['accepted'] for r in group),
                          'affected_sources32':sum(r['loss32']>1e-8 for r in group),'affected_sources128':sum(r['loss128']>1e-8 for r in group),
                          'maximum_loss32':max(r['loss32'] for r in group),'maximum_loss128':max(r['loss128'] for r in group),
                          'new_cross_component_pairs128':sum(r['new_cross_component_pairs128'] for r in group),
                          'positive_pairs32':sum(r['positive_pairs32'] for r in group),'positive_pairs128':sum(r['positive_pairs128'] for r in group),
                          'recovered32':sum(r['recovered32'] for r in group),'recovered128':sum(r['recovered128'] for r in group)})
    report={'sources':14,'paired_conditions':len(paired),'nested_original_nodes_verified':True,
            'shared_distances_independently_verified':True,'old32_conditions_reproduced_on_first_three':True,
            'all_128_controls_available':all(r['controls']==128 for r in new['records']),
            'primary_aggregates':aggregate,'scope':'Fitting-cohort coverage sensitivity; no new safety guarantee'}
    (root/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    final=[r for r in paired if r['model']=='ternary_route' and r['threshold']==0.]
    x=np.arange(len(final));fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    ax.bar(x-.18,[r['loss32'] for r in final],.36,label='32 matched controls')
    ax.bar(x+.18,[r['loss128'] for r in final],.36,label='128 matched controls')
    ax.set_xticks(x,[r['source'] for r in final],rotation=55)
    ax.set_ylabel('Maximum incremental sampled loss')
    ax.set_ylim(0,1.08);ax.legend();ax.grid(axis='y',alpha=.2)
    ax.set_title('Identical top-20 candidate additions; only nested control coverage changes\nLoss 1 includes a new connection between GT-disconnected controls',fontsize=10)
    fig.savefig(root/'coverage_sensitivity.jpg',dpi=130);plt.close(fig)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
