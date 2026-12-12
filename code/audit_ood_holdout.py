"""Replay the complete frozen OOD scores, then describe source-level variation."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score


SCORES = ('score_max', 'matched_platt', 'matched_geometry', 'native_path')


def measures(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    assert np.isin(y, [0, 1]).all() and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    if not len(y):
        return dict(n=0, positive=0, ap=None, brier=None, ece10=None)
    ece = 0.
    for b in range(10):
        mask = (p >= b / 10) & ((p < (b + 1) / 10) if b < 9 else (p <= 1))
        if mask.any():
            ece += mask.sum() / len(y) * abs(y[mask].mean() - p[mask].mean())
    return dict(n=len(y), positive=int(y.sum()),
                ap=float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
                brier=float(np.mean((p - y) ** 2)), ece10=float(ece))


def components(n, edges):
    """Independent disjoint-set counter, retaining all isolated nodes."""
    parent = list(range(n))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        a, b = root(int(a)), root(int(b))
        parent[a] = b
    return len({root(i) for i in range(n)})


class WeightedAP:
    """Exact tie-grouped weighted AP; source repeats are integer row weights."""
    def __init__(self, y, p):
        self.order = np.argsort(-p, kind='stable')
        self.y = y[self.order]
        ordered = p[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]

    def __call__(self, weights):
        w = weights[self.order]
        positive, total = np.sum(w * self.y), np.sum(w)
        if positive == 0 or positive == total:
            return None
        group_pos = np.add.reduceat(w * self.y, self.starts)
        group_all = np.add.reduceat(w, self.starts)
        tp, seen = np.cumsum(group_pos), np.cumsum(group_all)
        precision = np.divide(tp, seen, out=np.zeros_like(tp, dtype=float), where=seen != 0)
        return float(np.sum(group_pos * precision) / positive)


def main():
    begin = time.monotonic()
    root = Path('experiments/results/2026-12-11/ood_holdout')
    output = Path('experiments/results/2026-12-12/ood_replay')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise FileExistsError('Completed replay exists')
    summary = json.loads((root / 'summary.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    frozen = json.loads((root / 'predictions_frozen.json').read_text())
    numeric_file = Path('experiments/results/2026-12-08/matched_calibration/models_numeric.json')
    numeric = json.loads(numeric_file.read_text())
    assert hashlib.sha256(numeric_file.read_bytes()).hexdigest() == summary['numeric_sha256']
    with gzip.open(root / 'candidates.csv.gz', 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    records = summary['records']
    assert len(records) == 13 and [r['tile_id'] for r in records] == protocol['sample_ids']
    assert len(rows) == summary['all_candidate_count']
    errors = []
    count_checks = 0
    def equal(actual, expected):
        nonlocal count_checks
        for key, value in actual.items():
            other = expected[key]
            if value is None:
                assert other is None
            else:
                error = abs(value - other)
                assert error < 1e-10, (key, value, other)
                errors.append(float(error))
        count_checks += 1
    arrays = {name: np.asarray([float(r[name]) for r in rows]) for name in SCORES}
    y = np.asarray([int(r['label4']) for r in rows])
    y8 = np.asarray([int(r['label8']) for r in rows])
    assert np.all(y <= y8)
    source_index = np.empty(len(rows), dtype=int)
    sources = np.asarray([r['source'] for r in rows])
    per = {name: [] for name in SCORES}
    structure, decisions = [], {name: {'accepted': 0, 'accepted_strict_negative': 0} for name in SCORES}
    raw_score_errors = []
    for si, record in enumerate(records):
        assert time.monotonic() - begin < 120
        source = record['source']
        idx = np.flatnonzero(sources == source)
        source_index[idx] = si
        current = [rows[i] for i in idx]
        assert len(current) == record['queries']
        assert y[idx].sum() == record['positive4'] and y8[idx].sum() == record['positive8']
        for name in SCORES:
            p = arrays[name][idx]
            m = measures(y[idx], p)
            per[name].append(m)
            equal(m, record['metrics'][name]['strict'])
            equal(measures(y8[idx], p), record['metrics'][name]['relaxed'])
            a = int((p > .5).sum()); negative = int(((p > .5) & (y[idx] == 0)).sum())
            assert a == record['metrics'][name]['accepted'] and negative == record['metrics'][name]['accepted_strict_negative']
            decisions[name]['accepted'] += a
            decisions[name]['accepted_strict_negative'] += negative
        for file, key, score in [('baseline.npz', 'baseline_sha256', 'score_max'),
                                 ('alternate.npz', 'alternate_sha256', 'native_path')]:
            path = Path('runs/ood_holdout') / source / file
            expected = next(r for r in frozen['records'] if r['source'] == source)[key]
            assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == expected == record[key]
            with np.load(path, allow_pickle=False) as z:
                query, values = z['query_edges'], z['edge_scores']
                if file == 'baseline.npz':
                    nodes, base = len(z['points_rc']), z['accepted_undirected_edges']
            grouped = {}
            for edge, value in zip(query, values):
                key_pair = tuple(sorted(map(int, edge)))
                grouped[key_pair] = max(grouped.get(key_pair, -np.inf), float(value))
            assert len(grouped) == len(current)
            assert len({(int(r['first']), int(r['last'])) for r in current}) == len(current)
            for r in current:
                error = abs(grouped[int(r['first']), int(r['last'])] - float(r[score]))
                assert error == 0.
                raw_score_errors.append(error)
        # Independently reconstruct the published numeric logistic mapping.
        for r in current:
            z = np.clip(float(r['score_max']), 1e-6, 1-1e-6)
            features = [np.log(z / (1-z)), float(r['endpoint_min']), float(r['straight_mean']), np.log1p(float(r['length_m']))]
            for name, model in numeric.items():
                logit = float(model['intercept'][0])
                for j, col in enumerate(model['columns']):
                    logit += (features[col] - model['mean'][j]) / model['scale'][j] * model['coefficient'][0][j]
                assert abs(float(expit(logit)) - float(r[name])) < 1e-12
        base_count = components(nodes, base)
        item = {'source': source, 'baseline_components': base_count, 'k': len(base), 'nodes': nodes}
        for condition in ('native_path_same_k', 'matched_geometry_same_k', 'native_path_05'):
            score = 'matched_geometry' if condition.startswith('matched_geometry') else 'native_path'
            selected = sorted(current, key=lambda r: (-float(r[score]), int(r['first']), int(r['last'])))[:len(base)] if condition.endswith('same_k') else [r for r in current if float(r[score]) > .5]
            edges = [(int(r['first']), int(r['last'])) for r in selected]
            number = components(nodes, edges)
            expected = record['graph_structure'][condition]
            assert len(edges) == expected['selected_edges'] and len(base) == expected['baseline_edges']
            assert base_count == expected['baseline_components_including_isolates']
            assert number == expected['selected_components_including_isolates']
            item[condition] = number
            item[condition + '_positive4'] = sum(int(r['label4']) for r in selected)
            item[condition + '_positive8'] = sum(int(r['label8']) for r in selected)
        structure.append(item)
    for name in SCORES:
        equal(measures(y, arrays[name]), summary['models'][name]['pooled'])
        equal({k: float(np.mean([r[k] for r in per[name] if r[k] is not None])) for k in ('ap', 'brier', 'ece10')}, summary['models'][name]['macro'])
    # Efficient source bootstrap: validate weighted/tied AP against sklearn on actual draws.
    engines = {name: WeightedAP(y, arrays[name]) for name in ('native_path', 'matched_geometry')}
    rng = np.random.default_rng(20261212)
    draws = {key: [] for key in ('pooled_ap', 'pooled_brier', 'macro_ap', 'macro_brier')}
    for repeat in range(1000):
        if time.monotonic() - begin > 120:
            raise TimeoutError('Frozen replay CPU budget exceeded')
        sampled = rng.integers(0, 13, 13)
        counts = np.bincount(sampled, minlength=13)
        weights = counts[source_index]
        ap = {name: engine(weights) for name, engine in engines.items()}
        if repeat < 3:
            for name in engines:
                expected = average_precision_score(y, arrays[name], sample_weight=weights)
                assert abs(ap[name] - expected) < 1e-12
        if all(v is not None for v in ap.values()):
            draws['pooled_ap'].append(ap['native_path'] - ap['matched_geometry'])
        draws['pooled_brier'].append(float(np.average((arrays['native_path']-y)**2 - (arrays['matched_geometry']-y)**2, weights=weights)))
        for metric in ('ap', 'brier'):
            paired = [(per['native_path'][i][metric], per['matched_geometry'][i][metric]) for i in sampled]
            delta = [a-b for a, b in paired if a is not None and b is not None]
            if delta:
                draws['macro_' + metric].append(float(np.mean(delta)))
    report = {'scope': 'Complete 13-source frozen score/structure replay; no fitting, inference, GT relabeling or sample selection',
              'supplemental_interval_scope': 'Post-hoc descriptive paired source bootstrap; systematic 13-tile sample is not a geographic probability sample',
              'sources': 13, 'queries': len(rows), 'positive4': int(y.sum()), 'positive8': int(y8.sum()),
              'metric_sets_replayed': count_checks, 'max_metric_error': max(errors), 'raw_score_max_error': max(raw_score_errors),
              'mapping_replay_passed': True, 'independent_component_counts_checked': 13*4,
              'structure': structure, 'decisions': decisions,
              'relaxed_pooled': {name: measures(y8, arrays[name]) for name in SCORES},
              'source_wins_C_vs_geometry': {key: sum((a[key] > b[key]) if key == 'ap' else (a[key] < b[key]) for a, b in zip(per['native_path'], per['matched_geometry']) if a[key] is not None and b[key] is not None) for key in ('ap','brier')},
              'paired_source_bootstrap_C_minus_geometry': {key: {'mean': float(np.mean(value)), 'ci95': np.quantile(value, [.025, .975]).tolist(), 'defined_draws': len(value)} for key, value in draws.items()},
              'bootstrap_seed': 20261212, 'bootstrap_repeats': 1000,
              'inputs_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'summary.json', root/'candidates.csv.gz', root/'predictions_frozen.json', numeric_file]},
              'wall_seconds': time.monotonic()-begin}
    (output/'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ('sources','queries','positive4','max_metric_error','source_wins_C_vs_geometry','paired_source_bootstrap_C_minus_geometry','wall_seconds')}))


if __name__ == '__main__':
    main()
