"""Actual-graph positive controls and fixed tolerance sensitivity, post-hoc."""

import csv
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np

from graph_corridor import GraphCorridorReference
from vector_crossing_audit import crossing_pairs


def main():
    started=time.monotonic()
    output=Path('experiments/results/2026-12-07/graph_corridor_candidates')
    root=Path('data/wildroad_train')
    with (output/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    paths=[json.loads(line) for line in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    prep=json.loads((root/'prepared.json').read_text())
    info={s['source']:s for s in prep['sources']}
    counts={str(radius):{'corridor_feasible':0,'graph_supported_proxy':0,'base4_negative_becomes_positive':0} for radius in (4.,5.,6.,8.)}
    records=[]
    generator=np.random.default_rng(20261207)
    for source in sorted({r['source'] for r in rows}):
        if time.monotonic()-started>300:
            raise TimeoutError('Five-minute CPU audit budget reached')
        graph=json.loads((root/'graphs_json'/(source+'.json')).read_text())
        ref=GraphCorridorReference(graph)
        raw_nodes=np.asarray(graph['nodes'])*.3
        original=nx.Graph()
        for a,b in graph['edges']:
            original.add_edge(a,b,weight=float(np.linalg.norm(raw_nodes[a]-raw_nodes[b])))
        controls=[[a,b] for a,b in graph['edges'][:20]]
        components=sorted(nx.connected_components(original),key=lambda c:(-len(c),min(c)))
        if components:
            members=sorted(components[0])
            if len(members)>1:
                for _ in range(10):
                    a,b=generator.choice(members,2,replace=False)
                    controls.append(nx.shortest_path(original,int(a),int(b),weight='weight'))
        failures=[]
        for path in controls:
            result=ref.evaluate(raw_nodes[path],radius=4.)
            if not result['graph_supported_proxy'] or result['geometry_support_fraction']!=1.:
                failures.append({'nodes':path,'result':result})
        if failures:
            (output/'oracle_failures.json').write_text(json.dumps({'source':source,'failures':failures},indent=2),encoding='utf-8')
            raise AssertionError('Actual GT route failed corridor positive control')
        crossings=crossing_pairs(graph)
        records.append({'source':source,'positive_controls':len(controls),'failures':len(failures),
                        'unnoded_intersecting_edge_pairs':len(crossings)})
        item=info[source]
        scale=np.array([item['height']*.3/item['grid_hw'][0],item['width']*.3/item['grid_hw'][1]])
        for row,saved in zip(rows,paths):
            if row['source']!=source:
                continue
            physical=np.asarray(saved['path_grid_rc'])*scale
            for radius in (4.,5.,6.,8.):
                result=ref.evaluate(physical,radius=radius)
                counts[str(radius)]['corridor_feasible']+=int(result['corridor_feasible'])
                counts[str(radius)]['graph_supported_proxy']+=int(result['graph_supported_proxy'])
                counts[str(radius)]['base4_negative_becomes_positive']+=int(row['graph_supported_proxy']=='False' and result['graph_supported_proxy'])
    report={'scope':'Post-hoc implementation and tolerance diagnostics; primary four-meter labels unchanged',
            'positive_controls':sum(r['positive_controls'] for r in records),'oracle_failures':0,
            'candidate_count':len(rows),'radius_sensitivity':counts,'per_source':records,
            'unnoded_intersecting_edge_pairs':sum(r['unnoded_intersecting_edge_pairs'] for r in records),
            'seconds':time.monotonic()-started}
    (output/'oracle_and_tolerance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
