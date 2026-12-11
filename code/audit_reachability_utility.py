"""Separate finite reachability recovery from clipped route-error improvement."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from single_bridge_effects import cross_bridge_effect

ROOT = Path(__file__).resolve().parents[1]
EPSILON = 1e-12


def main():
    started = time.monotonic()
    results = []
    hashes = {}
    for directory, name, label in [('single_bridge', 'development', 'beneficial_strict'),
                                    ('single_bridge_roleout', 'roleout', 'beneficial_strict'),
                                    ('joint_native_pilot', 'training_pilot', 'functional')]:
        file = ROOT / 'experiments/results/2026-12-11' / directory / 'candidates.csv.gz'
        hashes[str(file.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(file.read_bytes()).hexdigest()
        with gzip.open(file, 'rt', encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            observed = row['observable'] == 'True'
            if not observed and row[label]:
                raise ValueError('Unknown functional label was assigned a binary value')
            gain = float(row['positive_pair_error_reduction_sum'])
            if not np.isfinite(gain) or gain < 0:
                raise ValueError('Invalid route-error reduction sum')
            if observed:
                expected = int(int(row['recovered_positive_pairs']) > 0
                    and int(row['new_false_reachable_pairs']) == 0
                    and float(row['maximum_shortening_loss']) <= 1e-8)
                if int(row[label]) != expected:
                    raise ValueError('Legacy finite-recovery proxy failed to replay')
        groups = []
        for source in sorted({row['source'] for row in rows}):
            subset = [row for row in rows if row['source'] == source]
            positive = [row for row in subset if row[label] == '1']
            utility = [row for row in positive if float(row['positive_pair_error_reduction_sum']) > EPSILON]
            joint = [row for row in positive if row['label4'] == '1']
            utility_joint = [row for row in utility if row['label4'] == '1']
            gains = [float(row['positive_pair_error_reduction_sum']) for row in positive]
            groups.append({'source': source, 'candidates': len(subset),
                           'observable': sum(row['observable'] == 'True' for row in subset),
                           'legacy_positive': len(positive), 'positive_route_gain': len(utility),
                           'zero_route_gain': len(positive) - len(utility),
                           'legacy_path_joint': len(joint), 'positive_route_gain_path_joint': len(utility_joint),
                           'minimum_positive_gain': min([g for g in gains if g > EPSILON], default=None)})
        fields = ['candidates', 'observable', 'legacy_positive', 'positive_route_gain',
                  'zero_route_gain', 'legacy_path_joint', 'positive_route_gain_path_joint']
        results.append({'group': name, **{field: sum(row[field] for row in groups) for field in fields},
                        'sources': groups, 'minimum_positive_gain':
                        min([row['minimum_positive_gain'] for row in groups
                             if row['minimum_positive_gain'] is not None], default=None)})
        if time.monotonic() - started > 60:
            raise TimeoutError('One-minute definition audit budget')
    controls = []
    for after in (199., 200., 201.):
        reference = np.array([[100.]])
        effect = cross_bridge_effect(reference, np.array([[after]]))
        # Independent clipped relative-error difference, with d_base=infinity.
        before_error = 1.
        after_error = min(abs(after - 100.) / 100., 1.)
        improvement = before_error - after_error
        if effect['recovered_positive_pairs'] != 1 or not np.isclose(
                effect['positive_pair_error_reduction_sum'], improvement, atol=1e-12):
            raise ValueError('Finite recovery and route-error control mismatch')
        controls.append({'reference_m': 100., 'after_m': after,
                         'recovered_finite_pair': True, 'clipped_route_error_reduction': improvement})
    report = {'scope': 'Post-hoc definition audit; old labels, fitted models and selection gates unchanged',
              'positive_gain_epsilon': EPSILON, 'groups': results, 'controls': controls,
              'inputs_sha256': hashes, 'wall_seconds': time.monotonic() - started,
              'interpretation': 'Finite route recovery alone does not imply a reduction in clipped relative path-length error'}
    out = ROOT / 'experiments/results/2026-12-11/reachability_utility'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps([{key: group[key] for key in ['group', 'legacy_positive', 'positive_route_gain',
          'zero_route_gain', 'legacy_path_joint', 'positive_route_gain_path_joint']} for group in results]))


if __name__ == '__main__':
    main()
