"""Post-hoc conditional confidence and edge-replacement structure diagnostics."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components,dijkstra

from analyze_samroad_native_confidence import metric
from bridge_only_pilot import weighted_graph


def structural_change(node_count,baseline,selected):
    baseline={tuple(sorted(map(int,e))) for e in baseline};selected={tuple(sorted(map(int,e))) for e in selected}
    graphs=[]
    for edges in (baseline,selected):
        g=nx.Graph();g.add_nodes_from(range(node_count));g.add_edges_from(edges);graphs.append(g)
    base,new=graphs;labels={v:i for i,group in enumerate(nx.connected_components(new)) for v in group}
    removed=baseline-selected;bridges={tuple(sorted(e)) for e in nx.bridges(base)}
    return {'baseline_edges':len(baseline),'selected_edges':len(selected),'retained':len(baseline&selected),'removed':len(removed),'promoted':len(selected-baseline),
            'removed_baseline_bridges':len(removed&bridges),'removed_edge_endpoints_disconnected':sum(labels[a]!=labels[b] for a,b in removed),
            'baseline_components_including_isolates':nx.number_connected_components(base),'selected_components_including_isolates':nx.number_connected_components(new)}


def read(file):
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/policy_conditioning');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing policy conditioning evidence')
    cohorts={
        'development14':('experiments/results/2026-12-08/samroad_fit_cohort/summary.json','experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz','experiments/results/2026-12-08/alignment_comparison/predictions.csv.gz'),
        'roleout11':('experiments/results/2026-12-08/alignment_roleout/summary.json','experiments/results/2026-12-08/alignment_roleout/candidates.csv.gz','experiments/results/2026-12-08/alignment_roleout_comparison/predictions.csv.gz')}
    reports={};promoted_rows=[]
    for cohort,(manifest,candidates,predictions) in cohorts.items():
        parent=json.loads(Path(manifest).read_text());rows=read(candidates);scored=read(predictions)
        key=lambda r:(r['source'],int(r['first']),int(r['last']))
        lookup={key(r):r for r in scored};assert len(lookup)==len(rows)==len(scored);assert set(lookup)==set(map(key,rows))
        groups={name:[] for name in ('accepted_base','nonbase_same_component','bridge_eligible','other_cross_or_isolated')};source_records=[]
        for record in parent['records']:
            if time.monotonic()-start>120:raise TimeoutError('Two-minute policy audit budget')
            source=record['source'];file=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz') if cohort=='development14' else Path(f'runs/alignment_roleout/{source}/baseline.npz')
            sha=record['cache_sha256'] if cohort=='development14' else record['baseline_sha256'];assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==sha
            with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
            graph=weighted_graph(points,edges);_,component=connected_components(graph,directed=False);incident=graph.getnnz(axis=1)>0
            current=[r for r in rows if r['source']==source];base={tuple(map(int,e)) for e in edges};k=len(base)
            for r in current:
                a,b=int(r['first']),int(r['last']);s=lookup[key(r)];assert abs(float(r['score_max'])-float(s['baseline']))<1e-12
                if (a,b) in base:group='accepted_base'
                elif component[a]==component[b]:group='nonbase_same_component'
                elif incident[a] and incident[b]:group='bridge_eligible'
                else:group='other_cross_or_isolated'
                groups[group].append(s)
            native={(int(r['first']),int(r['last'])) for r in current if float(lookup[key(r)]['native_path'])>.5}
            ranked=sorted(current,key=lambda r:(-float(lookup[key(r)]['native_path']),int(r['first']),int(r['last'])))[:k]
            same={(int(r['first']),int(r['last'])) for r in ranked}
            changes={name:structural_change(len(points),base,selected) for name,selected in (('native_05',native),('native_same_k',same))}
            source_records.append({'source':source,'conditions':changes})
            for condition,selected in (('native_05',native),('native_same_k',same)):
                promoted=sorted(selected-base)
                starts=sorted({a for a,b in promoted});dist=dijkstra(graph,directed=False,indices=starts) if starts else np.empty((0,len(points)))
                distances={a:values for a,values in zip(starts,dist)}
                for a,b in promoted:
                    d=float(distances[a][b]);length=float(np.linalg.norm(points[a]-points[b]));s=lookup[(source,a,b)]
                    promoted_rows.append({'cohort':cohort,'source':source,'condition':condition,'first':a,'last':b,'base_connected':bool(np.isfinite(d)),
                        'base_distance_m':d if np.isfinite(d) else None,'length_m':length,'base_distance_over_chord':d/length if np.isfinite(d) else None,
                        **{name:s[name] for name in ('label4','label8','baseline','matched_geometry','native_path')}})
        group_reports={}
        for group,data in groups.items():
            y=np.asarray([int(r['label4']) for r in data]);y8=np.asarray([int(r['label8']) for r in data]);models={}
            for name in ('baseline','matched_platt','matched_geometry','native_path'):
                p=np.asarray([float(r[name]) for r in data]);accept=p>.5
                models[name]={'strict':metric(y,p),'relaxed':metric(y8,p),'accepted':int(accept.sum()),'accepted_strict_positive':int((accept&(y==1)).sum()),'accepted_relaxed_negative':int((accept&(y8==0)).sum())}
            group_reports[group]={'queries':len(data),'strict_positive':int(y.sum()),'relaxed_positive':int(y8.sum()),'models':models}
        assert sum(g['queries'] for g in group_reports.values())==len(rows)
        aggregate={condition:{field:sum(r['conditions'][condition][field] for r in source_records) for field in source_records[0]['conditions'][condition]} for condition in ('native_05','native_same_k')}
        for condition in aggregate:
            p=[r for r in promoted_rows if r['cohort']==cohort and r['condition']==condition]
            aggregate[condition]['promoted_already_connected']=sum(r['base_connected'] for r in p)
            aggregate[condition]['promoted_mean_length_m']=float(np.mean([r['length_m'] for r in p])) if p else None
        reports[cohort]={'groups':group_reports,'sources':source_records,'aggregate_structural_counts':aggregate,
                         'candidate_sha256':hashlib.sha256(Path(candidates).read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(Path(predictions).read_bytes()).hexdigest()}
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(promoted_rows[0]));writer.writeheader();writer.writerows(promoted_rows)
    (out/'promoted_edges.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0))
    report={'scope':'Post-hoc conditional proxy and graph-structure audit, no fitting or official metric substitution','cohorts':reports,'wall_seconds':time.monotonic()-start,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_policy_conditioning_audit_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({name:{'groups':{g:{'n':d['queries'],'positive':d['strict_positive'],'native_ap':d['models']['native_path']['strict']['ap'],'native_brier':d['models']['native_path']['strict']['brier']} for g,d in r['groups'].items()},'structure':r['aggregate_structural_counts']} for name,r in reports.items()}),flush=True)


if __name__=='__main__':main()
