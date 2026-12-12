"""Frozen pipeline-level additions evaluated on identical reference controls."""
import csv
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from bridge_only_pilot import weighted_graph
from component_damage_audit import ConnectivityDamageCounter
from clip_reference_graph import clip_reference_graph
from edge_projection_controls import node_first_edge_fallback
from functional_graph_diagnostics import (pixel_edge_universe, distances, selected_distances,
                                           endpoint_attached_distances, functional_losses)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--context-check', action='store_true')
    context_check = parser.parse_args().context_check
    out = Path('experiments/results/2026-12-12/common_control_context' if context_check
               else 'experiments/results/2026-12-12/common_control_replay')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        raise FileExistsError('Keep frozen common-control outcomes')
    inventory = json.loads(Path('experiments/results/2026-12-12/cross_pipeline_inventory/summary.json').read_text())
    hashes = {}
    def digest(path):
        path = Path(path)
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        key = str(path).replace('\\', '/')
        if key in inventory['input_sha256']:
            assert value == inventory['input_sha256'][key], key
        hashes[key] = value
        return value
    def read(path):
        digest(path)
        with Path(path).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    def budget():
        if time.monotonic() - start > 600:
            raise TimeoutError('Ten-minute common-control budget')
    labels = read('experiments/results/2026-12-07/tolerance_fit/per_candidate.csv')
    scores = read('experiments/results/2026-12-07/tolerance_models/oof_predictions.csv')
    path_file = Path('runs/graph_corridor_candidates/paths.jsonl')
    digest(path_file)
    paths = [json.loads(line) for line in path_file.read_text().splitlines()]
    assert len(labels) == len(scores) == len(paths) == 2636
    manifest_file = Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json')
    digest(manifest_file)
    manifest = json.loads(manifest_file.read_text())
    score_file = Path('experiments/results/2026-12-08/alignment_comparison/predictions.csv.gz')
    digest(score_file)
    raw_scores = gzip.decompress(score_file.read_bytes())
    old = json.loads(Path('experiments/results/2026-12-08/alignment_comparison/summary.json').read_text())
    assert hashlib.sha256(raw_scores).hexdigest() == old['raw_predictions_sha256']
    import io
    sam_scores = list(csv.DictReader(io.StringIO(raw_scores.decode('utf-8'))))
    records = []
    stop_reason = 'complete'
    for number, meta in enumerate(sorted(manifest['records'], key=lambda r: r['source'])):
        budget()
        begin = time.monotonic()
        source = meta['source']
        scale = np.asarray(meta['actual_gsd_yx'])
        file = Path(f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert digest(file) == meta['cache_sha256']
        with np.load(file, allow_pickle=False) as bundle:
            sam_points = bundle['points_rc'] * scale
            sam_edges = bundle['accepted_undirected_edges']
        base_sam = weighted_graph(sam_points, sam_edges)
        _, component = connected_components(base_sam, directed=False)
        incident = base_sam.getnnz(axis=1) > 0
        sam_pool = [r for r in sam_scores if r['source'] == source and float(r['baseline']) <= .5
                    and incident[int(r['first'])] and incident[int(r['last'])]
                    and component[int(r['first'])] != component[int(r['last'])]]
        sam_pool.sort(key=lambda r: (-float(r['native_path']), int(r['first']), int(r['last'])))
        probability_file = Path(f'runs/graph_corridor_candidates/{source}.npy')
        digest(probability_file)
        probability = np.load(probability_file, allow_pickle=False)
        h, w = probability.shape
        assert [h, w] == meta['model_hw']
        assert np.allclose(np.asarray(meta['original_hw']) * .3 / [h, w], scale, atol=1e-12)
        mask = probability >= .7
        mask[:64] = False; mask[-64:] = False; mask[:, :64] = False; mask[:, -64:] = False
        seg_pool = []
        for i, r in enumerate(labels):
            if r['source'] != source or r['predicted_connected'] != '0':
                continue
            path = np.asarray(paths[i]['path_grid_rc'], dtype=int)
            if np.all(path >= [64, 64]) and np.all(path <= [h-64, w-64]):
                seg_pool.append(i)
        seg_pool.sort(key=lambda i: (-float(scores[i]['ternary_route']), i))
        k = min(20, len(seg_pool), len(sam_pool))
        selected_seg = seg_pool[:k]
        selected_sam = [(int(r['first']), int(r['last'])) for r in sam_pool[:k]]
        universe = pixel_edge_universe(mask, [paths[i]['path_grid_rc'] for i in selected_seg], scale)
        assert universe['count'] <= 500000
        be = universe['base_edges']
        u, v, weights = universe['u'][be], universe['v'][be], universe['weights'][be]
        seg_graph = csr_matrix((np.r_[weights, weights], (np.r_[u,v], np.r_[v,u])), shape=(universe['count'],)*2)
        active = np.flatnonzero(seg_graph.getnnz(axis=1) > 0)
        seg_xy = np.column_stack(np.divmod(universe['vertices'][active], w)) * scale
        gt_file = Path(f'data/wildroad_train/graphs_json/{source}.json')
        digest(gt_file)
        gt = json.loads(gt_file.read_text()); gt['nodes'] = (np.asarray(gt['nodes']) * .3).tolist()
        truth = clip_reference_graph(gt, [64*scale[0], 64*scale[1], (h-64)*scale[0], (w-64)*scale[1]])
        truth_points = np.asarray(truth['nodes'])
        originals = np.asarray([i for i, identity in enumerate(truth['identities']) if identity[0] == 'node'], dtype=int)
        targets = truth_points[originals]
        seg_offset, near = cKDTree(seg_xy).query(targets)
        seg_known = set(np.flatnonzero(seg_offset <= 4))
        old_count = len(sam_points)
        sam_points, sam_edges, sam_chosen, sam_matched, sam_offset, _ = node_first_edge_fallback(sam_points, sam_edges, targets)
        sam_graph = weighted_graph(sam_points, sam_edges)
        prefix = np.arange(min(16, old_count))
        assert np.allclose(selected_distances(base_sam, prefix), selected_distances(sam_graph, prefix))
        common = sorted(seg_known & set(map(int, sam_chosen)), key=lambda i: truth['identities'][originals[i]][1])
        if len(common) < 8:
            stop_reason = 'insufficient_common_controls'
            records.append({'source': source, 'supported': False, 'common_controls': len(common)})
            break
        assert len(common)**2 * 8 * 8 <= 256*1024**2
        lookup = {int(v): j for j, v in enumerate(sam_chosen)}
        sam_positions = np.asarray([lookup[i] for i in common])
        sam_controls = sam_matched[sam_positions]
        seg_controls = active[near[common]]
        offsets = {'SegRoad': seg_offset[common], 'SAM_Road': sam_offset[sam_positions]}
        reference = selected_distances(weighted_graph(truth_points, truth['edges']), originals[common])
        seg_before = distances(universe, [], seg_controls, chunk_size=32)
        budget()
        seg_after = distances(universe, list(range(k)), seg_controls, chunk_size=32)
        sam_before = selected_distances(sam_graph, sam_controls)
        sam_after = selected_distances(weighted_graph(sam_points, [*sam_edges, *selected_sam]), sam_controls)
        assert np.allclose(dijkstra(seg_graph, directed=False, indices=seg_controls[:8])[:,seg_controls[:8]], seg_before[:8,:8])
        assert np.allclose(dijkstra(sam_graph, directed=False, indices=sam_controls[:8])[:,sam_controls[:8]], sam_before[:8,:8])
        outcomes = {}
        for name, before, after in [('SegRoad', seg_before, seg_after), ('SAM_Road', sam_before, sam_after)]:
            assert np.allclose(before, before.T) and np.allclose(after, after.T)
            assert np.allclose(np.diag(before), 0) and np.allclose(np.diag(after), 0)
            assert np.all(after <= before + 1e-7)
            before = endpoint_attached_distances(before, offsets[name])
            after = endpoint_attached_distances(after, offsets[name])
            zero = functional_losses(reference, before, before)
            assert zero['maximum_loss'] == 0 and zero['recovered_positive_pairs'] == 0
            r = functional_losses(reference, before, after)
            a,b = np.triu_indices(len(common),1)
            positive = np.isfinite(reference[a,b]) & (reference[a,b] > 0)
            r['maximum_shortening_loss'] = float(np.where(positive,r.pop('loss_vector'),0).max())
            if context_check:
                ref = reference[a,b][positive]
                def errors(matrix):
                    values = matrix[a,b][positive]
                    result = np.ones(len(ref))
                    finite = np.isfinite(values)
                    result[finite] = np.minimum(1, np.abs(values[finite]-ref[finite])/ref[finite])
                    return result
                r['baseline_mean_clipped_error'] = float(errors(before).mean()) if len(ref) else None
                r['after_mean_clipped_error'] = float(errors(after).mean()) if len(ref) else None
                if len(ref):
                    assert np.isclose(r['baseline_mean_clipped_error']-r['after_mean_clipped_error'],
                                      r['mean_distance_error_improvement'], atol=1e-12)
                graph = seg_graph if name == 'SegRoad' else sam_graph
                control = seg_controls if name == 'SegRoad' else sam_controls
                count, comps = connected_components(graph, directed=False)
                _, gt_comps = connected_components(weighted_graph(truth_points, truth['edges']), directed=False)
                counter = ConnectivityDamageCounter(count, comps[control], gt_comps[originals[common]], originals[common])
                added = (np.concatenate([universe['candidate_edges'][i] for i in range(k)]) if k else np.array([], dtype=int))
                links = zip(universe['u'][added], universe['v'][added]) if name == 'SegRoad' else selected_sam
                for first, last in links:
                    counter.link(comps[first], comps[last])
                assert counter.new_pairs == r['new_false_reachable_pairs']
                r['independent_component_counter_passed'] = True
            outcomes[name] = r
        record = {'source': source, 'supported': True, 'common_controls': len(common), 'reference_original_nodes':
                  [truth['identities'][originals[i]][1] for i in common], 'clipped_original_nodes': len(originals),
                  'seg_matchable': len(seg_known), 'sam_matchable': len(sam_chosen), 'accepted_each': k,
                  'seg_pool': len(seg_pool), 'sam_pool': len(sam_pool), 'seg_selected_indices': selected_seg,
                  'sam_selected_edges': selected_sam, 'fixed_offsets_m': {n:v.tolist() for n,v in offsets.items()},
                  'outcomes': outcomes, 'seconds': time.monotonic()-begin}
        records.append(record)
        (out/'progress.json').write_text(json.dumps({'records': records},indent=2))
        print(json.dumps({k:record[k] for k in ('source','common_controls','accepted_each','outcomes','seconds')}),flush=True)
        if number == 2 and not all(r['supported'] and r['seconds'] < 45 for r in records):
            stop_reason = 'three_source_resource_gate'; break
    result = {'scope':'Previously viewed development sources; common-control set additions, not architecture-only or independent evaluation',
              'records':records,'stop_reason':stop_reason,'all_fourteen_completed':len(records)==14 and all(r['supported'] for r in records),
              'input_sha256':hashes,'wall_seconds':time.monotonic()-start}
    if result['all_fourteen_completed']:
        result['macro_distance_error_improvement']={name:float(np.mean([r['outcomes'][name]['mean_distance_error_improvement'] for r in records]))
            for name in ('SegRoad','SAM_Road') if all(r['outcomes'][name]['mean_distance_error_improvement'] is not None for r in records)}
    if context_check:
        previous = json.loads(Path('experiments/results/2026-12-12/common_control_replay/summary.json').read_text())
        assert len(previous['records']) == len(records)
        for old, new in zip(previous['records'], records):
            for key in ('source','reference_original_nodes','accepted_each','seg_selected_indices','sam_selected_edges','fixed_offsets_m'):
                assert old[key] == json.loads(json.dumps(new[key]))
            for model in old['outcomes']:
                for key, value in old['outcomes'][model].items():
                    assert np.isclose(value,new['outcomes'][model][key]) if value is not None else new['outcomes'][model][key] is None
        result['previous_populations_selections_and_outcomes_replayed'] = True
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'completed_sources':len(records),'stop_reason':stop_reason,'wall_seconds':result['wall_seconds']}),flush=True)


if __name__ == '__main__':
    main()
