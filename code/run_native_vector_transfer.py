"""Fixed three-source transfer with original vector GT and explicit GSD."""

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
import torch

from model import SegRoad
from run_apls_controls import graph_json
from run_source_graph_metrics import skeleton_adjacency
from wildroad_transfer_pilot import MODEL_SHA, SOURCES


def model_grid_shape(height, width, native_gsd=.3, input_gsd=500/512):
    return round(height * native_gsd / input_gsd), round(width * native_gsd / input_gsd)


def native_graph(graph):
    points = [tuple(float(v) * .3 for v in point) for point in graph["nodes"]]
    result = {point: [] for point in points}
    if len(result) != len(points):
        raise ValueError("Coordinate scaling merged distinct vertices")
    for a, b in graph["edges"]:
        result[points[a]].append(points[b])
        result[points[b]].append(points[a])
    return result


def run_metric(folder, truth, predicted, kind, prefix):
    binary = Path("runs/toolchains/apls.exe").resolve()
    topo = Path("runs/vendor/MaGRoad/wildroad_metrics/metrics/topo/main.py").resolve()
    destination = folder / f"{prefix}_{kind}.txt"
    if destination.exists():
        raise FileExistsError(destination)
    if kind == "apls":
        command = [str(binary), str(truth.with_suffix(".json")), str(predicted.with_suffix(".json")), str(destination)]
    else:
        command = [sys.executable, str(topo), "-graph_gt", str(truth), "-graph_prop", str(predicted),
                   "-matching_threshold", ".00006", "-interval", ".00008", "-r", ".00220", "-output", str(destination)]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(".venv/metric-tools").resolve())
    start = time.monotonic()
    try:
        process = subprocess.run(command, env=env, cwd=folder, capture_output=True, text=True, errors="replace", timeout=180)
        code, log, error = process.returncode, process.stdout + "\n" + process.stderr, None
    except subprocess.TimeoutExpired as exc:
        code, log, error = None, str(exc), "180-second metric timeout"
    (folder / f"{prefix}_{kind}.log").write_text(log, encoding="utf-8")
    value = None
    if code == 0 and kind == "apls" and destination.exists():
        numbers = [float(v) for v in destination.read_text().split()]
        if len(numbers) == 3 and np.isfinite(numbers).all():
            value = {"directional": numbers[:2], "mean": numbers[2]}
    elif code == 0 and kind == "topo":
        found = re.findall(r"precision=([\d.eE+-]+) overall-recall=([\d.eE+-]+)", log)
        if found:
            precision, recall = map(float, found[-1])
            value = {"precision": precision, "recall": recall,
                     "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0}
    if code == 0 and value is None:
        error = "No finite parseable metric"
    return {"returncode": code, "error": error, "seconds": time.monotonic()-start, "value": value}


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    run = Path("runs/native_vector_transfer").resolve()
    output = Path("experiments/results/2026-12-07/native_vector_transfer")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    root = Path("data/wildroad_validation")
    checkpoint = Path("runs/mass_roads/full_1108/stage_2/best.pt")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == MODEL_SHA
    model = SegRoad(model_size="s").to("cuda")
    model.load_state_dict(torch.load(checkpoint, map_location="cuda")["model"])
    model.eval()
    records = []
    for source in SOURCES:
        if time.monotonic()-started > 1800:
            raise TimeoutError("Thirty minute run budget exceeded")
        folder = run / source
        folder.mkdir(exist_ok=True)
        (folder / "debug").mkdir(exist_ok=True)
        image_path = root / "raw" / f"{source}.jpg"
        graph_path = root / "graphs_json" / f"{source}.json"
        with Image.open(image_path) as image:
            width, height = image.size
            grid_h, grid_w = model_grid_shape(height, width)
            rgb = np.asarray(image.convert("RGB").resize((grid_w, grid_h), Image.Resampling.BILINEAR))
        padded = np.pad(rgb, ((128,384),(128,384),(0,0)), mode="reflect")
        probability = np.empty((grid_h, grid_w), dtype=np.float32)
        windows = 0
        with torch.inference_mode():
            for row in range(0, grid_h, 256):
                for column in range(0, grid_w, 256):
                    if time.monotonic()-started > 1800:
                        raise TimeoutError("Native inference exceeded budget")
                    h, w = min(256, grid_h-row), min(256, grid_w-column)
                    patch = padded[row:row+512, column:column+512].astype(np.float32)/255
                    tensor = torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).to("cuda")
                    logits, _ = model(tensor)
                    probability[row:row+h,column:column+w] = torch.sigmoid(logits)[0,0,128:128+h,128:128+w].cpu().numpy()
                    windows += 1
        native = np.asarray(Image.fromarray(probability).resize((width,height), Image.Resampling.BILINEAR))
        np.save(folder / "probability_native.npy", native)
        raw = json.loads(graph_path.read_text())
        truth = native_graph(raw)
        pixel_graph = skeleton_adjacency(native >= .7)
        predicted = {(r*.3,c*.3): [(y*.3,x*.3) for y,x in neighbors] for (r,c),neighbors in pixel_graph.items()}
        for name, graph in (("gt",truth),("prediction",predicted)):
            (folder/f"{name}.p").write_bytes(pickle.dumps(graph))
            (folder/f"{name}.json").write_text(json.dumps(graph_json(graph)),encoding="utf-8")
        record = {"source":source,"width":width,"height":height,"model_grid_hw":[grid_h,grid_w],"windows":windows,
                  "actual_input_gsd_yx":[height*.3/grid_h,width*.3/grid_w],
                  "gt_nodes":len(truth),"gt_edges":sum(map(len,truth.values()))//2,
                  "prediction_nodes":len(predicted),"prediction_edges":sum(map(len,predicted.values()))//2,
                  "image_sha256":hashlib.sha256(image_path.read_bytes()).hexdigest(),
                  "original_graph_sha256":hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                  "probability_sha256":hashlib.sha256((folder/"probability_native.npy").read_bytes()).hexdigest()}
        for kind in ("apls","topo"):
            own = run_metric(folder,folder/"gt.p",folder/"gt.p",kind,"identity")
            record[f"identity_{kind}"]=own
            value = own["value"]["mean" if kind=="apls" else "f1"] if own["value"] else None
            record[f"prediction_{kind}"] = run_metric(folder,folder/"gt.p",folder/"prediction.p",kind,"prediction") if value is not None and abs(value-1)<=.001 else {"skipped":"GT identity check failed"}
        records.append(record)
        (output/"progress.json").write_text(json.dumps({"records":records},indent=2),encoding="utf-8")
        print(json.dumps(record),flush=True)
    summary={"complete":True,"sources":records,"checkpoint_sha256":MODEL_SHA,"threshold":.7,
             "author_commit":"765c8786d756e0b63d5385e3ddcc44f05e1dfa5f",
             "scope":"Development transfer on three previously viewed full validation images; native vector GT; not MaGRoad predictions or entire benchmark",
             "plan_sha256_lf":hashlib.sha256(Path("experiments/2026-12-07_native_vector_transfer_plan.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
             "wall_seconds":time.monotonic()-started}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
