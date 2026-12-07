"""Replay all known crossing prefixes and plot the first three cases."""

import csv
import hashlib
import json
import os
from pathlib import Path

import networkx as nx
import numpy as np
from shapely import wkt

from analyze_vector_shortcuts import weighted_graph
from incremental_shortcut_loss import fixed_pair_distances, shortening_loss, split_crossings


def main():
    root = Path('experiments/results/2026-12-07/vector_crossings')
    with (root/'per_crossing.csv').open(newline='',encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    crossings = []
    for row in rows:
        if row['intersection_type'] != 'Point':
            raise ValueError('This prototype requires single point crossings')
        point = wkt.loads(row['intersection_wkt'])
        crossings.append({**row,'first_edge':int(row['first_edge']),
                          'second_edge':int(row['second_edge']),'point_rc':[point.y,point.x]})
    crossings.sort(key=lambda c:(c['source'],c['first_edge'],c['second_edge']))
    records = []
    for source in sorted({c['source'] for c in crossings}):
        selected = [c for c in crossings if c['source'] == source]
        file = Path('data/wildroad_validation/graphs_json')/(source+'.json')
        graph = json.loads(file.read_text())
        original, _ = weighted_graph(graph)
        baseline, links = split_crossings(graph,selected)
        pairs = sorted({tuple(sorted((a,b))) for c in selected
                        for a in graph['edges'][c['first_edge']] for b in graph['edges'][c['second_edge']] if a != b})
        reference = fixed_pair_distances(original,pairs)
        before = fixed_pair_distances(baseline,pairs)
        if not np.allclose(reference,before,rtol=1e-12,atol=1e-8):
            raise AssertionError('Splitting changed original control-pair distances')
        if not np.isfinite(reference).all() or min(reference) <= 0:
            raise ValueError('Observed crossing controls must have positive finite GT distances')
        nodes = set(baseline.nodes)
        previous_distances = before
        previous_losses = [0.]*len(pairs)
        prefixes = []
        for count in range(len(links)+1):
            if count:
                baseline.add_edge(*links[count-1],weight=0.)
            assert set(baseline.nodes) == nodes
            after = fixed_pair_distances(baseline,pairs)
            losses = [shortening_loss(r,b,a) for r,b,a in zip(reference,before,after)]
            assert all(a <= b+1e-8 for a,b in zip(after,previous_distances))
            assert all(a+1e-10 >= b for a,b in zip(losses,previous_losses))
            prefixes.append({'accepted_candidates':count,'distances_m':after,'pair_losses':losses,
                             'maximum_loss':max(losses),'mean_loss':float(np.mean(losses))})
            previous_distances, previous_losses = after, losses
        records.append({'source':source,'graph_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                        'original_nodes':len(original),'fixed_nodes':len(nodes),'candidates':selected,
                        'control_pairs':pairs,'reference_distances_m':reference,'prefixes':prefixes})
    output = {'scope':'Controlled additions on annotation graphs; not model scores, repair results or calibrated risk',
              'valid_source_count':len(records),'crossing_count':len(crossings),
              'ordering':'source, first original edge ID, second original edge ID; no learned confidence',
              'fixed_node_and_monotonicity_checks_passed':True,'records':records}
    (root/'incremental_loss.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    plot_cases(root,crossings[:3])
    print(json.dumps({'sources':len(records),'crossings':len(crossings),
                      'final_max_losses':{r['source']:r['prefixes'][-1]['maximum_loss'] for r in records}},indent=2))


def plot_cases(root,cases):
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig,axes = plt.subplots(len(cases),1,figsize=(11,11))
    for ax,crossing in zip(np.atleast_1d(axes),cases):
        graph = json.loads((Path('data/wildroad_validation/graphs_json')/(crossing['source']+'.json')).read_text())
        original,nodes = weighted_graph(graph)
        changed,links = split_crossings(graph,[crossing])
        changed.add_edge(*links[0],weight=0.)
        pairs = [(a,b) for a in graph['edges'][crossing['first_edge']] for b in graph['edges'][crossing['second_edge']]]
        a,b = max(pairs,key=lambda p:1-nx.shortest_path_length(changed,*p,weight='weight')/nx.shortest_path_length(original,*p,weight='weight'))
        before = nx.shortest_path(original,a,b,weight='weight')
        after = nx.shortest_path(changed,a,b,weight='weight')
        positions = {i:point for i,point in enumerate(nodes)}
        for node in set(links[0]):
            if node >= len(nodes):
                positions[node] = np.asarray(crossing['point_rc'])*.3
        route_before, route_after = np.array([positions[n] for n in before]),np.array([positions[n] for n in after])
        extent = np.vstack([route_before,route_after])
        lower,upper = extent.min(0)-20,extent.max(0)+20
        segments = [nodes[[u,v]][:,::-1] for u,v in graph['edges'] if np.all(nodes[[u,v]].max(0)>=lower) and np.all(nodes[[u,v]].min(0)<=upper)]
        ax.add_collection(LineCollection(segments,colors='.8',linewidths=1))
        ax.plot(route_before[:,1],route_before[:,0],color='#1765aa',lw=3,label='Original graph shortest route')
        ax.plot(route_after[:,1],route_after[:,0],color='#d85b13',lw=2,ls='--',label='After hypothetical turn insertion')
        point = np.asarray(crossing['point_rc'])*.3
        ax.scatter([point[1]],[point[0]],marker='x',s=90,c='black',zorder=5)
        ax.scatter(nodes[[a,b],1],nodes[[a,b],0],s=40,c='#1b7135',zorder=6)
        distance_before = nx.shortest_path_length(original,a,b,weight='weight')
        distance_after = nx.shortest_path_length(changed,a,b,weight='weight')
        ax.set_title(f"{crossing['source']}, edges {crossing['first_edge']}/{crossing['second_edge']}: "
                     f"{distance_before:.1f} m -> {distance_after:.1f} m ({1-distance_after/distance_before:.1%} shorter)")
        ax.set_xlim(lower[1],upper[1]); ax.set_ylim(upper[0],lower[0])
        ax.set_aspect('equal'); ax.set_xlabel('Column distance (m)'); ax.set_ylabel('Row distance (m)')
        ax.legend(loc='best',fontsize=8)
    fig.suptitle('First three sorted cases; maximum over four endpoint pairs within each case\n'
                 'Controlled annotation-graph modification, not observed model errors',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(root/'controlled_shortcuts.jpg',dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    main()
