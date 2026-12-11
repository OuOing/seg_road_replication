"""Inventory patch-local supervision without claiming global repair labels."""
import csv
import gzip
import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]


def main():
    started = time.monotonic()
    inputs = {}

    def hashed(path):
        if time.monotonic() - started > 120:
            raise TimeoutError('Supervision inventory exceeded 120-second CPU budget')
        inputs[str(path.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    corpus_path = hashed(ROOT / 'experiments/results/2026-12-08/target_alignment/corpus.json')
    records = [row for row in json.loads(corpus_path.read_text())['records']
               if row['role'] == 'backbone_fit' and row['common_train_eligible']]
    if len(records) != 469 or len({row['source'] for row in records}) != 61:
        raise ValueError('Frozen eligible training cohort changed')
    feature_path = hashed(ROOT / 'runs/matched_calibration/features.csv')
    features = defaultdict(list)
    with feature_path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['role'] == 'backbone_fit':
                features[row['stem']].append(row)
    if set(features) != {row['stem'] for row in records}:
        raise ValueError('Native-query feature patches differ from frozen training cohort')
    patches = []
    for record in records:
        file = hashed(ROOT / 'runs/target_alignment/corpus' / (record['stem'] + '.npz'))
        key = str(file.relative_to(ROOT)).replace('\\', '/')
        if inputs[key] != record['corpus_sha256']:
            raise ValueError(f'Corpus hash changed: {record["stem"]}')
        with np.load(file, allow_pickle=False) as bundle:
            n = len(bundle['native_points'])
            pairs = bundle['native_pairs'][bundle['native_valid']]
            labels = bundle['native_path'][bundle['native_valid']]
        label_by_pair = {}
        for pair, label in zip(pairs, labels):
            identity = tuple(sorted(map(int, pair)))
            if identity[0] < 0 or identity[1] >= n or identity[0] == identity[1]:
                raise ValueError('Invalid native endpoint IDs')
            if identity in label_by_pair and label_by_pair[identity] != int(label):
                raise ValueError('Inconsistent duplicated path label')
            label_by_pair[identity] = int(label)
        rows = features[record['stem']]
        identities = [(int(row['first']), int(row['last'])) for row in rows]
        if len(set(identities)) != len(rows) or set(identities) != set(label_by_pair):
            raise ValueError('Saved query IDs differ from corpus')
        edges = []
        for identity, row in zip(identities, rows):
            p = float(row['score_max'])
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid frozen score')
            if int(float(row['label'])) != label_by_pair[identity]:
                raise ValueError('Saved proxy label differs from corpus')
            if (row['accepted'] == 'True') != (p > .5):
                raise ValueError('Saved original acceptance differs from frozen threshold')
            if row['source'] != record['source']:
                raise ValueError('Source role mismatch')
            if p > .5:
                edges.extend([identity, identity[::-1]])
        edges = np.asarray(edges, dtype=int).reshape(-1, 2)
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
        _, component = connected_components(graph, directed=False)
        degree = graph.getnnz(axis=1)
        rejected = [row for row in rows if float(row['score_max']) <= .5]
        pool = [row for row in rejected
                if degree[int(row['first'])] > 0 and degree[int(row['last'])] > 0
                and component[int(row['first'])] != component[int(row['last'])]]
        patches.append({'source': record['source'], 'stem': record['stem'],
                        'queries': len(rows), 'accepted': len(edges) // 2,
                        'rejected': len(rejected), 'patch_bridge_pool': len(pool),
                        'patch_bridge_path4_positive': sum(int(float(row['label'])) for row in pool)})
    fields = ['queries', 'accepted', 'rejected', 'patch_bridge_pool', 'patch_bridge_path4_positive']
    sources = []
    for source in sorted({row['source'] for row in patches}):
        subset = [row for row in patches if row['source'] == source]
        sources.append({'source': source, 'patches': len(subset),
                        **{field: sum(row[field] for row in subset) for field in fields}})
    training_sources = {row['source'] for row in records}
    native_sources = set()
    for directory in ('samroad_fit_cohort', 'alignment_roleout'):
        file = hashed(ROOT / 'experiments/results/2026-12-08' / directory / 'summary.json')
        native_sources.update(row['source'] for row in json.loads(file.read_text())['records'])
    totals = {field: sum(row[field] for row in patches) for field in fields}
    if totals['queries'] != 70115:
        raise ValueError('Frozen training-query denominator changed')
    report = {'scope': 'Training patch-local inventory only; not global bridge or functional supervision',
              'training_sources': len(sources), 'eligible_patches': len(patches), 'totals': totals,
              'sources_with_patch_bridge': sum(row['patch_bridge_pool'] > 0 for row in sources),
              'sources_with_path_positive_patch_bridge': sum(row['patch_bridge_path4_positive'] > 0 for row in sources),
              'declared_native_manifest_sources': len(native_sources),
              'training_sources_covered_in_declared_native_manifests': sorted(training_sources & native_sources),
              'global_functional_labels_available_from_these_inputs': False,
              'joint_positive_count': None,
              'decision': 'Do not train a joint repair head from patch-local disconnection; a frozen full-source state and fixed matching protocol are required',
              'sources': sources, 'inputs_sha256': inputs, 'wall_seconds': time.monotonic() - started}
    out = ROOT / 'experiments/results/2026-12-11/joint_supervision_feasibility'
    out.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(patches[0]))
    writer.writeheader()
    writer.writerows(patches)
    (out / 'patch_counts.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'), mtime=0))
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('training_sources', 'eligible_patches', 'totals',
          'sources_with_path_positive_patch_bridge', 'training_sources_covered_in_declared_native_manifests',
          'global_functional_labels_available_from_these_inputs', 'wall_seconds')}))


if __name__ == '__main__':
    main()
