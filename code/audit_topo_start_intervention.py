"""Oracle self-identity diagnosis only; not a correction for model evaluation."""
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
    start = time.monotonic()
    vendor = Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo').resolve()
    expected = json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())['source_sha256']
    assert all(sha(vendor / file) == digest for file, digest in expected.items())
    sys.path.insert(0, str(Path('.venv/metric-tools').resolve()))
    sys.path.insert(0, str(vendor))
    import topo
    original = topo.TOPOGeneratePairs
    old_argv = sys.argv
    folder = Path('runs/topo_start_intervention').resolve()
    folder.mkdir(parents=True, exist_ok=True)
    out = Path('experiments/results/2026-12-11/topo_start_intervention')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        raise FileExistsError('Preserve the first intervention experiment')
    graph_file = Path('runs/alignment_graph_outcomes/data128/gt.p').resolve()
    records = []
    for orientation, offsets in [(False, False), (True, False), (False, True), (True, True)]:
        name = f'orientation_{int(orientation)}_offsets_{int(offsets)}'
        destination = folder / (name + '.txt')
        if destination.exists():
            raise FileExistsError(destination)
        differences = []

        def intervention(gps, reference, starts, *args, **kwargs):
            result = original(gps, reference, starts, *args, **kwargs)
            if len(result) != len(starts):
                raise ValueError('Incomplete GT self-start mapping')
            corrected = {}
            for key, value in result.items():
                item = starts[key]
                n1, n2, d1, d2 = item[2:6]
                if set(value[1:3]) != {n1, n2}:
                    raise ValueError('Projection is on a different reference edge')
                a, b = value[1:3]
                projected = {a: value[3], b: value[4]}
                reference_distance = {n1: d1, n2: d2}
                differences.append({'seed': int(key), 'reversed': a != n1,
                    'maximum_offset_difference': float(max(abs(projected[node] - reference_distance[node]) for node in (a, b)))})
                if orientation:
                    a, b = n1, n2
                distances = reference_distance if offsets else projected
                corrected[key] = [value[0], a, b, distances[a], distances[b], *value[5:]]
            return corrected

        topo.TOPOGeneratePairs = intervention
        sys.argv = [str(vendor / 'main.py'), '-graph_gt', str(graph_file), '-graph_prop', str(graph_file),
                    '-matching_threshold', '.00006', '-interval', '.00008', '-r', '.00220', '-output', str(destination)]
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                runpy.run_path(str(vendor / 'main.py'), run_name='__main__')
        finally:
            topo.TOPOGeneratePairs = original
            sys.argv = old_argv
        (folder / (name + '.log')).write_text(log.getvalue(), encoding='utf-8')
        p, r = map(float, re.findall(r'precision=([\d.eE+-]+) overall-recall=([\d.eE+-]+)', log.getvalue())[-1])
        local = pickle.loads(destination.with_suffix('.topo.p').read_bytes())
        records.append({'condition': name, 'reference_orientation': orientation, 'reference_offsets': offsets,
                        'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r),
                        'local_deficient': sum(row[2] < 1 or row[3] < 1 for row in local[1]),
                        'starts': len(differences), 'original_reversed_starts': sum(row['reversed'] for row in differences),
                        'maximum_original_offset_difference': max(row['maximum_offset_difference'] for row in differences),
                        'start_differences': differences})
        if time.monotonic() - start > 60:
            raise TimeoutError('Predeclared one-minute intervention execution budget')
    old = json.loads(Path('experiments/results/2026-12-11/topo_identity_diagnosis/summary.json').read_text())
    if records[0]['f1'] != old['f1']:
        raise ValueError('Unchanged intervention control did not reproduce original identity')
    report = {'scope': 'GT-to-itself oracle start intervention only; not corrected official or model scores',
              'records': records, 'original_identity_retained': True,
              'vendor_source_sha256': expected, 'vendor_unchanged': all(sha(vendor / file) == digest for file, digest in expected.items()),
              'gt_sha256': sha(graph_file), 'code_sha256': sha(__file__), 'wall_seconds': time.monotonic() - start,
              'limitation': 'Reference node IDs/offsets exist only for the same-graph control; this intervention cannot be applied to a distinct predicted graph'}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps([{k: row[k] for k in ('condition', 'f1', 'local_deficient', 'starts')} for row in records]))


if __name__ == '__main__':
    main()
