"""Minimal counterexample for orientation-dependent author TOPO sampling."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def main():
    vendor = Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo').resolve()
    sys.path.insert(0, str(Path('.venv/metric-tools').resolve()))
    sys.path.insert(0, str(vendor))
    import graph
    import topo
    step, threshold, radius = .00008, .00006, .00220
    latitude, longitude = 41., -71.
    length = 1.9 * step
    road = graph.RoadGraph()
    road.addEdge(0, latitude, longitude, 1, latitude + length, longitude)
    road.ReverseDirectionLink()
    nodes = sorted(road.nodes)
    assert len(nodes) == 2
    first, last = nodes
    a = road.TOPOWalk(1, step=step, r=radius, direction=False, newstyle=True,
                     nid1=first, nid2=last, dist1=length/2, dist2=length/2)
    b = road.TOPOWalk(1, step=step, r=radius, direction=False, newstyle=True,
                     nid1=last, nid2=first, dist1=length/2, dist2=length/2)

    def matching(left, right):
        admissible = np.zeros((len(left), len(right)), dtype=bool)
        for i, u in enumerate(left):
            for j, v in enumerate(right):
                n1, n2 = topo.latlonNorm(u[2:]), topo.latlonNorm(v[2:])
                angle = 1 - abs(n1[0]*n2[0] + n1[1]*n2[1])
                admissible[i, j] = topo.distance(u, v) < threshold and angle < .22
        result = maximum_bipartite_matching(csr_matrix(admissible), perm_type='column')
        return int((result >= 0).sum()), admissible.tolist()

    identity, _ = matching(a, a)
    reversal, mask = matching(a, b)
    assert len(a) == len(b) == 2 and identity == 2 and reversal == 1
    out = Path('experiments/results/2026-12-11/topo_reversal_control')
    out.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'Manual two-node sampler counterexample; not full official TOPO benchmark',
              'step_degrees': step, 'threshold_degrees': threshold, 'edge_length_degrees': length,
              'same_midpoint_seed_distances': [length/2, length/2],
              'forward_samples': [[float(v) for v in row] for row in a],
              'reverse_samples': [[float(v) for v in row] for row in b],
              'same_orientation_matching': identity, 'reversed_orientation_matching': reversal,
              'reverse_admissibility': mask, 'independent_matching': 'SciPy index-based maximum bipartite matching',
              'interpretation': 'The initial edge is sampled from an endpoint in fixed steps, so reversing endpoints changes sampling phase when edge length is not an integer multiple of step',
              'vendor_sha256': {file: hashlib.sha256((vendor/file).read_bytes()).hexdigest() for file in ('graph.py', 'topo.py')},
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('same_orientation_matching', 'reversed_orientation_matching', 'scope')}))


if __name__ == '__main__':
    main()
