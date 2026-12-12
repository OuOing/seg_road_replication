"""Check reusable assets, not a cross-model performance evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def main():
    started = time.monotonic()
    hashes = {}
    def fingerprint(path):
        if time.monotonic() - started > 60:
            raise TimeoutError('Sixty-second inventory budget')
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[str(path).replace('\\', '/')] = digest
        return digest
    def load(path):
        fingerprint(path)
        return json.loads(Path(path).read_text())
    def rows(path):
        fingerprint(path)
        with Path(path).open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    base = Path('experiments/results/2026-12-07')
    labels = rows(base / 'tolerance_fit/per_candidate.csv')
    scores = rows(base / 'tolerance_models/oof_predictions.csv')
    path_file = Path('runs/graph_corridor_candidates/paths.jsonl')
    fingerprint(path_file)
    paths = [json.loads(line) for line in path_file.read_text().splitlines()]
    assert len(labels) == len(scores) == len(paths) == 2636
    metadata = {r['source']: r for r in load(base / 'tolerance_fit/summary.json')['records']}
    sam = load('experiments/results/2026-12-08/samroad_fit_cohort/summary.json')
    sam_sources = {r['source'] for r in sam['records']}
    seg_distance = load('experiments/results/2026-12-08/all_matched_distances/endpoint_connectors/summary.json')
    seg_distance = {r['source']: r for r in seg_distance['records']}
    sam_effects = load('experiments/results/2026-12-11/single_bridge/summary.json')
    sam_effects = {r['source']: r for r in sam_effects['records']}
    records = []
    for source in sorted(metadata):
        file = Path('runs/graph_corridor_candidates') / (source + '.npy')
        fingerprint(file)
        probability = np.load(file, allow_pickle=False)
        assert probability.ndim == 2 and np.isfinite(probability).all()
        indices = [i for i, r in enumerate(labels) if r['source'] == source]
        for i in indices:
            assert paths[i]['source'] == source
            assert scores[i].get('source', source) == source
            coordinates = np.asarray(paths[i]['path_grid_rc'])
            assert coordinates.ndim == 2 and coordinates.shape[1] == 2
            assert (coordinates >= 0).all() and (coordinates < probability.shape).all()
        gt = Path('data/wildroad_train/graphs_json') / (source + '.json')
        assert fingerprint(gt) == sam_effects[source]['gt_sha256']
        d = seg_distance[source]
        records.append({'source': source, 'seg_queries': len(indices), 'seg_probability_hw': list(probability.shape),
                        'seg_all_matched_controls': d['controls'],
                        'sam_node_plus_edge_controls': sam_effects[source]['matched_gt_controls'],
                        'seg_historical_gt_hash_present': 'gt_sha256' in d,
                        'current_gt_matches_sam_audit': True})
    assert set(metadata) == sam_sources and len(records) == 14
    result = {'scope': 'Asset availability only; common-control outcome replay not yet performed',
              'sources': 14, 'seg_queries_and_paths_aligned': 2636, 'records': records,
              'all_probability_caches_finite_and_paths_in_bounds': True,
              'shared_gt_source_ids': True, 'geographic_independence_verified': False,
              'fair_performance_comparison_completed': False,
              'decision': 'Write a three-source common-control replay protocol; do not merge the old unequal-population summaries',
              'input_sha256': hashes, 'wall_seconds': time.monotonic() - started}
    out = Path('experiments/results/2026-12-12/cross_pipeline_inventory')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['sources', 'seg_queries_and_paths_aligned',
                      'fair_performance_comparison_completed', 'wall_seconds']}))


if __name__ == '__main__':
    main()
