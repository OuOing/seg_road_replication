"""Apply controlled author metrics to explicitly raster-derived source graphs."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from run_apls_controls import graph_json


def skeleton_adjacency(mask):
    skeleton = skeletonize(np.asarray(mask, dtype=bool))
    points = np.argwhere(skeleton)
    graph = {tuple(map(int, point)): [] for point in points}
    for row, column in graph:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            other = (row + dy, column + dx)
            if other in graph:
                graph[row, column].append(other)
                graph[other].append((row, column))
    return graph


def main():
    started = time.monotonic()
    run = Path("runs/source_graph_metrics")
    output = Path("experiments/results/2026-12-07/source_graph_metrics")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    binary = Path("runs/toolchains/apls.exe").resolve()
    topo = Path("runs/vendor/MaGRoad/wildroad_metrics/metrics/topo/main.py").resolve()
    cache = Path("runs/full_model_path_fidelity")
    cache_protocol = json.loads(Path("experiments/results/2026-12-07/path_fidelity/summary.json").read_text())
    assert cache_protocol["complete"] and cache_protocol["checkpoint_sha256"] == "852b8c9f73b162fab98247cd505d5a4df5cb682d55ea0a2d97a5c4ea1423c288"
    names = Path("data/mass_roads_tiles/splits/valid.txt").read_text().split()
    sources = sorted({name.rsplit("_y", 1)[0] for name in names})
    assert len(sources) == 14 and len(names) == 126
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(".venv/metric-tools").resolve())
    env["OMP_NUM_THREADS"] = "2"
    records = []

    def evaluate(folder, gt_path, pred_path, kind, name):
        result = folder / f"{name}_{kind}.txt"
        if result.exists():
            raise FileExistsError(f"Refusing to append a previous metric result: {result}")
        if kind == "apls":
            command = [str(binary), str(gt_path.with_suffix(".json").resolve()), str(pred_path.with_suffix(".json").resolve()), str(result.resolve())]
        else:
            command = [sys.executable, str(topo), "-graph_gt", str(gt_path.resolve()), "-graph_prop", str(pred_path.resolve()),
                       "-matching_threshold", ".00006", "-interval", ".00008", "-r", ".00110", "-output", str(result.resolve())]
        begin = time.monotonic()
        try:
            process = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, errors="replace", timeout=60)
            log, code, error = process.stdout + "\n" + process.stderr, process.returncode, None
        except subprocess.TimeoutExpired as exc:
            log, code, error = str(exc), None, "60-second metric timeout"
        (folder / f"{name}_{kind}.log").write_text(log, encoding="utf-8")
        value = None
        if code == 0:
            if kind == "apls" and result.exists():
                numbers = [float(v) for v in result.read_text().split()]
                value = {"directional": numbers[:2], "mean": numbers[2]} if len(numbers) == 3 and np.isfinite(numbers).all() else None
            elif kind == "topo":
                found = re.findall(r"precision=([\d.eE+-]+) overall-recall=([\d.eE+-]+)", log)
                if found:
                    precision, recall = map(float, found[-1])
                    value = {"precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
        if code == 0 and value is None:
            error = "No finite, parseable metric result"
        return {"returncode": code, "error": error, "seconds": time.monotonic() - begin, "value": value}

    for index, source in enumerate(sources):
        if time.monotonic() - started > 3600:
            raise TimeoutError("Declared one-hour metric budget exceeded")
        folder = (run / source).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "debug").mkdir(exist_ok=True)
        probability = np.empty((1500, 1500), dtype=np.float32)
        source_names = [name for name in names if name.startswith(source + "_y")]
        assert len(source_names) == 9
        positions = set()
        for tile in source_names:
            match = re.search(r"_y(\d+)_x(\d+)$", tile)
            row, column = map(int, match.groups())
            positions.add((row, column))
            with np.load(cache / f"{tile}.npz", allow_pickle=False) as data:
                resized = Image.fromarray(data["probability"]).resize((500, 500), Image.Resampling.BILINEAR)
                probability[row:row + 500, column:column + 500] = np.asarray(resized)
        assert positions == {(r, c) for r in (0, 500, 1000) for c in (0, 500, 1000)}
        with Image.open(Path("data/mass_roads_full/masks") / f"{source}.tif") as image:
            target = np.asarray(image.convert("L")) > 0
        assert target.shape == (1500, 1500)
        truth, predicted = skeleton_adjacency(target), skeleton_adjacency(probability >= .7)
        for name, graph in (("gt", truth), ("prediction", predicted)):
            (folder / f"{name}.p").write_bytes(pickle.dumps(graph))
            (folder / f"{name}.json").write_text(json.dumps(graph_json(graph)), encoding="utf-8")
        record = {"source": source, "gt_nodes": len(truth), "gt_edges": sum(map(len, truth.values())) // 2,
                  "prediction_nodes": len(predicted), "prediction_edges": sum(map(len, predicted.values())) // 2,
                  "mosaic_float32_sha256": hashlib.sha256(probability.tobytes()).hexdigest(),
                  "gt_graph_sha256": hashlib.sha256((folder / "gt.json").read_bytes()).hexdigest(),
                  "prediction_graph_sha256": hashlib.sha256((folder / "prediction.json").read_bytes()).hexdigest()}
        for kind in ("apls", "topo"):
            own = evaluate(folder, folder / "gt.p", folder / "gt.p", kind, "identity")
            record[f"identity_{kind}"] = own
            check = own["value"]["mean" if kind == "apls" else "f1"] if own["value"] else None
            record[f"prediction_{kind}"] = evaluate(folder, folder / "gt.p", folder / "prediction.p", kind, "prediction") if check is not None and abs(check - 1) < 1e-5 else {"skipped": "Identity check not applicable or failed"}
        records.append(record)
        (output / "progress.json").write_text(json.dumps({"processed_sources": len(records), "records": records}, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
        if index == 2:
            gate = all(r[f"identity_{kind}"]["value"] and r.get(f"prediction_{kind}", {}).get("value")
                       and r[f"identity_{kind}"]["seconds"] < 30 and r[f"prediction_{kind}"]["seconds"] < 30
                       for r in records for kind in ("apls", "topo"))
            if not gate:
                print("Predeclared three-source gate failed; no expansion", flush=True)
                break
    summary = {"scope": "Validation-only raster-derived graphs, not native vector benchmark or repair evaluation",
               "author_commit": "765c8786d756e0b63d5385e3ddcc44f05e1dfa5f", "processed_sources": len(records),
               "planned_sources": 14, "expanded_to_all": len(records) == 14,
               "checkpoint_sha256": "852b8c9f73b162fab98247cd505d5a4df5cb682d55ea0a2d97a5c4ea1423c288",
               "probability_mosaic": "512 scores bilinear to 500 native pixels, nonoverlapping 3x3 mosaic; threshold 0.7",
               "graph_rule": "All skeleton pixels as vertices; all undirected 8-neighbor edges; meters at native 1m/px",
               "records": records, "wall_seconds": time.monotonic() - started}
    summary["means"] = {}
    for kind in ("apls", "topo"):
        values = [r[f"prediction_{kind}"]["value"]["mean" if kind == "apls" else "f1"] for r in records if r.get(f"prediction_{kind}", {}).get("value")]
        summary["means"][kind] = {"defined_sources": len(values), "mean": float(np.mean(values)) if values else None}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["means"]), flush=True)


if __name__ == "__main__":
    main()
