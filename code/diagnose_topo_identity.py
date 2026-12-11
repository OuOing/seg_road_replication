"""Observe author TOPO without changing its returned samples or matches."""
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import runpy
import sys
import time

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    vendor = Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo').resolve()
    control = json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())
    for name, digest in control['source_sha256'].items():
        if sha(vendor / name) != digest:
            raise ValueError('Author evaluator changed: ' + name)
    source = Path('runs/alignment_graph_outcomes/data128').resolve()
    target = Path('runs/topo_identity_diagnosis_v2').resolve()
    target.mkdir(parents=True, exist_ok=True)
    output = Path('experiments/results/2026-12-11/topo_identity_diagnosis')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists() or (target / 'observed.txt').exists():
        raise FileExistsError('Keep the original identity diagnosis')
    sys.path.insert(0, str(Path('.venv/metric-tools').resolve()))
    sys.path.insert(0, str(vendor))
    import graph
    import topo
    original_walk = graph.RoadGraph.TOPOWalk
    original_match = topo.HopcroftKarp
    walks, matches = [], []

    def observed_walk(*args, **kwargs):
        if time.monotonic() - started > 60:
            raise TimeoutError('One-minute observed-evaluator deadline')
        result = original_walk(*args, **kwargs)
        counter = Counter(result)
        walks.append({'seed': len(walks) // 3, 'kind': ['marbles', 'holes', 'holes_bidirection'][len(walks) % 3],
                      'samples': len(result), 'unique_tuple_keys': len(counter),
                      'duplicates': [{'sample': [float(v) for v in key], 'multiplicity': n}
                                     for key, n in counter.items() if n > 1]})
        return result

    def observed_match(bigraph):
        implementation = original_match(bigraph)
        is_sample_match = all(isinstance(key, tuple) and len(key) == 4 for key in bigraph)
        class Observer:
            def maximum_matching(self):
                result = implementation.maximum_matching()
                if is_sample_match:
                    matches.append({'seed': (len(walks) - 1) // 3,
                                    'unique_left_keys_with_neighbors': len(bigraph),
                                    'matched_pairs': len(result) // 2})
                return result
        return Observer()

    graph.RoadGraph.TOPOWalk = observed_walk
    topo.HopcroftKarp = observed_match
    previous_argv = sys.argv
    sys.argv = [str(vendor / 'main.py'), '-graph_gt', str(source / 'gt.p'),
                '-graph_prop', str(source / 'gt.p'), '-matching_threshold', '.00006',
                '-interval', '.00008', '-r', '.00220', '-output', str(target / 'observed.txt')]
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            runpy.run_path(str(vendor / 'main.py'), run_name='__main__')
    finally:
        graph.RoadGraph.TOPOWalk = original_walk
        topo.HopcroftKarp = original_match
        sys.argv = previous_argv
    (target / 'observed.log').write_text(buffer.getvalue(), encoding='utf-8')
    (target / 'observations.json').write_text(json.dumps({'walks': walks, 'matches': matches}, indent=2))
    old = pickle.loads((source / 'identity_topo.topo.p').read_bytes())
    current = pickle.loads((target / 'observed.topo.p').read_bytes())
    if len(walks) != 3 * len(old[0]) or len(matches) != 2 * len(old[0]):
        raise ValueError('Unexpected author walk/matching call structure')
    if not np.allclose(np.asarray(old[1], dtype=float), np.asarray(current[1], dtype=float), atol=0, rtol=0):
        raise ValueError('Observation did not exactly reproduce old local outputs')
    # TOPO121 reorders returned rows by precision; the output text retains seed order.
    raw_scores = {int(seed): (float(p), float(r)) for seed, p, r in re.findall(
        r'^(\d+) .* Precesion ([\d.eE+-]+) Recall ([\d.eE+-]+)',
        (target / 'observed.txt').read_text(), flags=re.MULTILINE)}
    if len(raw_scores) != len(old[0]):
        raise ValueError('Cannot recover all original seed-local scores')
    seeds = []
    for seed in range(len(old[0])):
        m, h, hb = walks[3 * seed:3 * seed + 3]
        pm, rm = matches[2 * seed:2 * seed + 2]
        if pm['seed'] != seed or rm['seed'] != seed:
            raise ValueError('Cannot align matching observations')
        precision, recall = pm['matched_pairs'] / m['samples'], rm['matched_pairs'] / h['samples']
        if not np.allclose([precision, recall], raw_scores[seed], atol=0, rtol=0):
            raise ValueError('Matching counts do not replay local score')
        seeds.append({'seed': seed, 'precision': precision, 'recall': recall,
                      'marbles': m, 'holes': h, 'holes_bidirection': hb,
                      'precision_matching': pm, 'recall_matching': rm,
                      'all_unique_left_keys_matched': pm['matched_pairs'] == m['unique_tuple_keys']
                          and rm['matched_pairs'] == h['unique_tuple_keys']})
    deficient = [row for row in seeds if row['precision'] < 1 or row['recall'] < 1]
    result = re.findall(r'precision=([\d.eE+-]+) overall-recall=([\d.eE+-]+)', buffer.getvalue())
    precision, recall = map(float, result[-1])
    report = {'scope': 'Observer-only replay of original data128 GT identity; no metric correction or model benchmark',
              'seeds': len(seeds), 'deficient_seeds': len(deficient),
              'duplicate_left_keys_explain_all_deficits': all(row['all_unique_left_keys_matched'] for row in deficient),
              'original_local_results_replayed_exactly': True,
              'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / (precision + recall),
              'deficient_details': deficient,
              'inputs_sha256': {'gt.p': sha(source / 'gt.p'),
                   'original_topo_output': sha(source / 'identity_topo.topo.p')},
              'vendor_source_sha256': control['source_sha256'], 'observer_code_sha256': sha(__file__),
              'vendor_files_unchanged': all(sha(vendor / name) == digest for name, digest in control['source_sha256'].items()),
              'wall_seconds': time.monotonic() - started}
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('seeds', 'deficient_seeds',
          'duplicate_left_keys_explain_all_deficits', 'original_local_results_replayed_exactly',
          'f1', 'vendor_files_unchanged', 'wall_seconds')}))


if __name__ == '__main__':
    main()
