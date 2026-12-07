"""Run untouched author TOPO on controlled, locally generated graphs."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time


def make_graph():
    nodes = [(float(200 + row * 400), float(200 + column * 400)) for row in range(3) for column in range(3)]
    graph = {point: [] for point in nodes}
    for row in range(3):
        for column in range(3):
            point = nodes[row * 3 + column]
            for dr, dc in ((0, 1), (1, 0)):
                if row + dr < 3 and column + dc < 3:
                    other = nodes[(row + dr) * 3 + column + dc]
                    graph[point].append(other)
                    graph[other].append(point)
    return graph


def main():
    run = Path("runs/topo_controls")
    output = Path("experiments/results/2026-12-07/topo_controls")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    vendor = Path("runs/vendor/MaGRoad/wildroad_metrics/metrics/topo")
    gt = make_graph()
    removed = {key: list(value) for key, value in gt.items()}
    first, second = (600., 200.), (600., 600.)
    removed[first].remove(second)
    removed[second].remove(first)
    added = {key: list(value) for key, value in gt.items()}
    first, second = (200., 200.), (1000., 1000.)
    added[first].append(second)
    added[second].append(first)
    shifted = {(x + 5000, y + 5000): [(a + 5000, b + 5000) for a, b in neighbors] for (x, y), neighbors in gt.items()}
    (run / "gt.p").write_bytes(pickle.dumps(gt))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(".venv/metric-tools").resolve())
    env["OMP_NUM_THREADS"] = "2"
    conditions = []
    for name, graph in (("identical", gt), ("removed_edge", removed), ("added_diagonal", added), ("shifted_5000m", shifted)):
        path = run / f"{name}.p"
        path.write_bytes(pickle.dumps(graph))
        result = run / f"{name}.txt"
        # Author evaluator appends; each controlled condition gets a fresh output.
        if result.exists():
            raise FileExistsError(f"Use a new run directory rather than overwrite {result}")
        command = [sys.executable, str(vendor / "main.py"), "-graph_gt", str(run / "gt.p"),
                   "-graph_prop", str(path), "-matching_threshold", "0.00006", "-interval", "0.00008",
                   "-r", "0.00110", "-output", str(result)]
        started = time.monotonic()
        try:
            process = subprocess.run(command, env=env, capture_output=True, text=True, errors="replace", timeout=120)
            log = process.stdout + "\n" + process.stderr
            error = None
            code = process.returncode
        except subprocess.TimeoutExpired as exc:
            log = str(exc)
            error, code = "120-second timeout", None
        (output / f"{name}.log").write_text(log, encoding="utf-8")
        match = re.findall(r"precision=([\d.eE+-]+) overall-recall=([\d.eE+-]+)", log)
        record = {"condition": name, "returncode": code, "error": error,
                  "seconds": time.monotonic() - started,
                  "precision": float(match[-1][0]) if match else None,
                  "recall": float(match[-1][1]) if match else None,
                  "graph_nodes": len(graph), "graph_undirected_edges": sum(map(len, graph.values())) // 2}
        conditions.append(record)
        print(json.dumps(record), flush=True)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in vendor.glob("*.py")}
    summary = {"author_commit": "765c8786d756e0b63d5385e3ddcc44f05e1dfa5f", "source_sha256": sources,
               "input_coordinate_unit": "meters; synthetic grid only", "matching_threshold": .00006,
               "sampling_interval": .00008, "propagation_radius": .00110,
               "scope": "Untouched author TOPO implementation control test; no model or benchmark results; APLS not run",
               "conditions": conditions}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
