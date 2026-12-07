"""Control-test the compiled, unchanged author APLS implementation."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

from run_topo_controls import make_graph


def graph_json(graph):
    nodes = list(graph)
    indices = {point: i for i, point in enumerate(nodes)}
    converted = [[41 - row / 111111, -71 + column / 111111 / math.cos(math.radians(41))]
                 for row, column in nodes]
    edges = {tuple(sorted((indices[a], indices[b]))) for a, neighbors in graph.items() for b in neighbors}
    return [converted, sorted(edges)]


def main():
    run = Path("runs/apls_controls")
    output = Path("experiments/results/2026-12-07/apls_controls")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    binary = Path("runs/toolchains/apls.exe").resolve()
    gt = make_graph()
    removed = {key: list(value) for key, value in gt.items()}
    a, b = (600., 200.), (600., 600.)
    removed[a].remove(b)
    removed[b].remove(a)
    added = {key: list(value) for key, value in gt.items()}
    a, b = (200., 200.), (1000., 1000.)
    added[a].append(b)
    added[b].append(a)
    shifted = {(r + 5000, c + 5000): [(x + 5000, y + 5000) for x, y in neighbors] for (r, c), neighbors in gt.items()}
    permuted = {key: list(reversed(gt[key])) for key in reversed(list(gt))}
    conditions = []
    for name, graph in (("identical", gt), ("permuted_ids", permuted), ("removed_edge", removed),
                        ("added_diagonal", added), ("shifted_5000m", shifted), ("empty_prediction", {})):
        folder = run / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "debug").mkdir(exist_ok=True)
        truth = folder / "gt.json"
        predicted = folder / "prediction.json"
        truth.write_text(json.dumps(graph_json(gt)), encoding="utf-8")
        predicted.write_text(json.dumps(graph_json(graph)), encoding="utf-8")
        result = folder / "result.txt"
        started = time.monotonic()
        try:
            process = subprocess.run([str(binary), str(truth.resolve()), str(predicted.resolve()), str(result.resolve())],
                                     cwd=folder, capture_output=True, text=True, errors="replace", timeout=120)
            log = process.stdout + "\n" + process.stderr
            code, error = process.returncode, None
        except subprocess.TimeoutExpired as exc:
            log, code, error = str(exc), None, "120-second timeout"
        (output / f"{name}.log").write_text(log, encoding="utf-8")
        values = [float(value) for value in result.read_text().split()] if result.exists() else []
        record = {"condition": name, "returncode": code, "error": error, "seconds": time.monotonic() - started,
                  "directional_scores_and_author_mean": values,
                  "finite_scores": all(math.isfinite(v) for v in values) if values else False}
        conditions.append(record)
        print(json.dumps(record), flush=True)
    source = Path("runs/vendor/MaGRoad/wildroad_metrics/metrics/apls/main.go")
    (output / "summary.json").write_text(json.dumps({"author_commit": "765c8786d756e0b63d5385e3ddcc44f05e1dfa5f",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "toolchain": "go1.23.5 windows/amd64",
        "parameters": "Unchanged author defaults; no small-tile flag", "conditions": conditions,
        "scope": "Synthetic control test of a particular author implementation; no model benchmark"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
