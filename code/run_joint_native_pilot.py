"""Bounded training-source feasibility; predictions are frozen before GT use."""
import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components, dijkstra
import torch

from analyze_samroad_native_confidence import native_queries
from bridge_only_pilot import weighted_graph
from clip_reference_graph import clip_reference_graph
from component_damage_audit import ConnectivityDamageCounter
from edge_projection_controls import node_first_edge_fallback
from finetune_samroad_domain import signature
from functional_graph_diagnostics import selected_distances, endpoint_attached_distances, functional_losses
from graph_corridor import GraphCorridorReference
from paired_native_inference import infer_paired
from samroad_inference_adapter import load_author_model
from single_bridge_effects import cross_bridge_effect

OUT = Path('experiments/results/2026-12-11/joint_native_pilot')
RUN = Path('runs/joint_native_pilot')
PLAN = Path('experiments/2026-12-11_joint_native_pilot_plan.md')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['predict', 'evaluate'], required=True)
    phase = parser.parse_args().phase
    started = time.monotonic()
    limit = 180 if phase == 'predict' else 120

    def budget():
        if time.monotonic() - started > limit:
            raise TimeoutError(f'{phase} exceeded predeclared {limit}-second limit')

    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    roles_file = Path('data/wildroad_train/source_roles.json')
    roles = json.loads(roles_file.read_text())
    sources = sorted(roles['backbone_fit'])[:3]
    if sources != ['data10', 'data103', 'data104']:
        raise ValueError('Predeclared training sources changed')
    trained = json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text())
    frozen_file = OUT / 'predictions_frozen.json'
    if phase == 'predict':
        if frozen_file.exists() or any(RUN.iterdir()):
            raise FileExistsError('Do not overwrite prior pilot predictions')
        torch.set_num_threads(2)
        base = Path('runs/samroad_domain_decoder/best.pt')
        head_file = Path('runs/target_alignment/native_path_best.pt')
        assert sha(base) == trained['protocol']['base_checkpoint_sha256']
        assert sha(head_file) == trained['head_sha256']['native_path']
        model, config, _ = load_author_model('runs/vendor/sam_road')
        model.load_state_dict(torch.load(base, map_location='cpu', weights_only=True)['state_dict'], strict=True)
        assert signature(model.image_encoder) == trained['protocol']['encoder_sha256']
        assert signature(model.map_decoder) == trained['protocol']['map_decoder_sha256']
        head = copy.deepcopy(model.topo_net)
        head.load_state_dict(torch.load(head_file, map_location='cpu', weights_only=True)['topo_state_dict'], strict=True)
        model.eval().to('cuda')
        head.eval().to('cuda')
        config.INFER_BATCH_SIZE = 1
        records = []
        total_bytes = 0
        for source in sources:
            budget()
            begin = time.monotonic()
            image_file = Path(f'data/wildroad_train/raw/{source}.jpg')
            with Image.open(image_file) as im:
                image = im.convert('RGB')
            w, h = image.size
            gh, gw = round(h * .3 / (500 / 512)), round(w * .3 / (500 / 512))
            scale = [h * .3 / gh, w * .3 / gw]
            rgb = np.asarray(image.resize((gw, gh), Image.Resampling.BILINEAR))
            cache, alternate, error = infer_paired(model, head, rgb, config, budget)
            assert error == 0 and np.isfinite(cache['probability'][cache['covered']]).all()
            folder = RUN / source
            folder.mkdir()
            a, b = folder / 'baseline.npz', folder / 'alternate.npz'
            np.savez_compressed(a, **cache)
            np.savez_compressed(b, **alternate)
            total_bytes += a.stat().st_size + b.stat().st_size
            if total_bytes > 200_000_000:
                raise ValueError('Pilot cache exceeds 200 MB')
            record = {'source': source, 'original_hw': [h, w], 'model_hw': [gh, gw],
                      'actual_gsd_yx': scale, 'image_sha256': sha(image_file),
                      'baseline_sha256': sha(a), 'alternate_sha256': sha(b),
                      'nodes': len(cache['points_rc']), 'edges': len(cache['accepted_undirected_edges']),
                      'baseline_context_error': error, 'seconds': time.monotonic() - begin}
            records.append(record)
            (OUT / 'progress.json').write_text(json.dumps({'records': records}, indent=2))
            print(json.dumps(record), flush=True)
            if len(records) == 1 and record['seconds'] > 90:
                raise RuntimeError('First-source 90-second timing gate failed')
        budget()
        frozen = {'scope': 'Previously fitted training sources only; not generalization evidence',
                  'sources': sources, 'records': records, 'cache_bytes': total_bytes,
                  'base_sha256': sha(base), 'head_sha256': sha(head_file),
                  'roles_sha256': sha(roles_file), 'config': vars(config),
                  'plan_sha256_lf': hashlib.sha256(PLAN.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
                  'wall_seconds': time.monotonic() - started}
        frozen_file.write_text(json.dumps(frozen, indent=2))
        return

    if (OUT / 'summary.json').exists():
        raise FileExistsError('Do not overwrite functional labels')
    frozen = json.loads(frozen_file.read_text())
    assert frozen['sources'] == sources and frozen['roles_sha256'] == sha(roles_file)
    assert frozen['base_sha256'] == trained['protocol']['base_checkpoint_sha256']
    assert frozen['head_sha256'] == trained['head_sha256']['native_path']
    assert frozen['plan_sha256_lf'] == hashlib.sha256(PLAN.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    records, rows = [], []
    for record in frozen['records']:
        budget()
        source = record['source']
        folder = RUN / source
        assert sha(folder / 'baseline.npz') == record['baseline_sha256']
        assert sha(folder / 'alternate.npz') == record['alternate_sha256']
        with np.load(folder / 'baseline.npz', allow_pickle=False) as bundle:
            cache = {key: bundle[key] for key in bundle.files}
        scale = np.asarray(record['actual_gsd_yx'])
        points = cache['points_rc'] * scale
        edges = cache['accepted_undirected_edges']
        original_graph = weighted_graph(points, edges)
        _, original_comp = connected_components(original_graph, directed=False)
        incident = original_graph.getnnz(axis=1) > 0
        pool = [(row, path) for row, path in native_queries(cache, scale)
                if row['score_max'] <= .5 and incident[row['first']] and incident[row['last']]
                and original_comp[row['first']] != original_comp[row['last']]]
        pool.sort(key=lambda value: (value[0]['first'], value[0]['last']))
        if len(pool) > 3000:
            raise ValueError('Source bridge pool exceeds predeclared cap')
        gt_file = Path(f'data/wildroad_train/graphs_json/{source}.json')
        raw = json.loads(gt_file.read_text())
        raw['nodes'] = (np.asarray(raw['nodes']) * .3).tolist()
        gh, gw = record['model_hw']
        truth = clip_reference_graph(raw, [64 * scale[0], 64 * scale[1],
                                          (gh - 64) * scale[0], (gw - 64) * scale[1]])
        gt = np.asarray(truth['nodes'])
        tg = weighted_graph(gt, truth['edges'])
        _, gt_comp = connected_components(tg, directed=False)
        reference = GraphCorridorReference(truth, scale=1)
        original = np.asarray([i for i, identity in enumerate(truth['identities']) if identity[0] == 'node'], dtype=int)
        if len(edges):
            points, edges, chosen, matched, offsets, _ = node_first_edge_fallback(points, edges, gt[original])
            controls = original[chosen]
        else:
            matched, controls, offsets = np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)
        if len(controls) > 2000:
            raise ValueError('Source controls exceed predeclared cap')
        base = weighted_graph(points, edges)
        component_count, comp = connected_components(base, directed=False)
        distances = (np.concatenate([dijkstra(base, directed=False, indices=matched[a:a + 32])
                                    for a in range(0, len(matched), 32)])
                     if len(matched) else np.empty((0, len(points))))
        ref_distances = selected_distances(tg, controls)
        baseline = endpoint_attached_distances(distances[:, matched], offsets)
        current = []
        for index, (row, path) in enumerate(pool):
            budget()
            a, b = row['first'], row['last']
            left, right = np.flatnonzero(comp[matched] == comp[a]), np.flatnonzero(comp[matched] == comp[b])
            after = (distances[left, a, None] + np.linalg.norm(points[a] - points[b])
                     + distances[right, b][None, :] + offsets[left, None] + offsets[right][None, :])
            effects = cross_bridge_effect(ref_distances[np.ix_(left, right)], after)
            counter = ConnectivityDamageCounter(component_count, comp[matched], gt_comp[controls], controls)
            added, _ = counter.link(comp[a], comp[b])
            assert added == effects['new_false_reachable_pairs']
            if index < 5:
                actual = endpoint_attached_distances(selected_distances(weighted_graph(points, [*edges, (a, b)]), matched), offsets)
                loss = functional_losses(ref_distances, baseline, actual)
                assert np.allclose(actual[np.ix_(left, right)], after, atol=1e-8, rtol=1e-10)
                assert loss['new_false_reachable_pairs'] == added
                assert loss['recovered_positive_pairs'] == effects['recovered_positive_pairs']
                first, last = np.triu_indices(len(controls), 1)
                positive = np.isfinite(ref_distances[first, last]) & (ref_distances[first, last] > 0)
                maximum = float(np.where(positive, loss['loss_vector'], 0).max()) if len(first) else 0.
                assert np.isclose(maximum, effects['maximum_shortening_loss'], atol=1e-8)
            path_positive = bool(reference.evaluate(path, 4)['graph_supported_proxy'])
            functional = (int(effects['recovered_positive_pairs'] > 0 and added == 0
                              and effects['maximum_shortening_loss'] <= 1e-8)
                          if effects['observable'] else None)
            current.append({'source': source, 'first': a, 'last': b, 'label4': int(path_positive),
                            'functional': functional, 'joint': int(path_positive and functional == 1)
                            if effects['observable'] else None, **effects})
        rows.extend(current)
        result = {'source': source, 'pool': len(current), 'controls': len(controls),
                  'observable': sum(row['observable'] for row in current),
                  'path_positive': sum(row['label4'] for row in current),
                  'functional_positive': sum(row['functional'] == 1 for row in current),
                  'joint_positive': sum(row['joint'] == 1 for row in current),
                  'counter_checks': len(current), 'dijkstra_checks': min(5, len(current)),
                  'gt_sha256': sha(gt_file)}
        records.append(result)
        print(json.dumps(result), flush=True)
    joint = sum(row['joint_positive'] for row in records)
    positive_sources = sum(row['joint_positive'] > 0 for row in records)
    gate = joint >= 10 and positive_sources >= 2
    summary = {'scope': 'Three already-fitted training sources; full-source supervision feasibility only',
               'records': records, 'joint_positive': joint, 'joint_positive_sources': positive_sources,
               'predeclared_expansion_gate_passed': gate, 'new_model_trained': False,
               'decision': 'Write a separate expansion protocol before any new model training' if gate
                   else 'Do not change pilot sources or tolerances to obtain a passing gate',
               'predictions_frozen_sha256': sha(frozen_file), 'wall_seconds': time.monotonic() - started}
    if rows:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (OUT / 'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))
    budget()
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'completed': True, 'joint_positive': joint, 'gate': gate,
                      'wall_seconds': time.monotonic() - started}), flush=True)


if __name__ == '__main__':
    main()
