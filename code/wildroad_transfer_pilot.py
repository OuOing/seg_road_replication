"""Frozen, fixed-window transfer diagnostic; no training or path-confidence claim."""

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import torch

from model import SegRoad


MODEL_SHA = "852b8c9f73b162fab98247cd505d5a4df5cb682d55ea0a2d97a5c4ea1423c288"
SOURCES = ("data154", "data155", "data156")


def center_origin(height, width, size=1024, halo=128):
    top, left = (height - size) // 2, (width - size) // 2
    if min(top, left) < halo or top + size + halo > height or left + size + halo > width:
        raise ValueError("Insufficient image context for the declared center window")
    return top, left


def raster_graph(graph, top, left, size):
    canvas = Image.new("L", (size, size))
    draw = ImageDraw.Draw(canvas)
    for first, second in graph["edges"]:
        a, b = graph["nodes"][first], graph["nodes"][second]
        # Input is row,column; Pillow expects x,y. Original coordinates stay intact.
        draw.line([(round(a[1] - left), round(a[0] - top)),
                   (round(b[1] - left), round(b[0] - top))], fill=255, width=1)
    return np.asarray(canvas) > 0


def alignment_counts(prediction, centerline, radius=4):
    prediction = np.asarray(prediction, dtype=bool)
    centerline = np.asarray(centerline, dtype=bool)
    if prediction.shape != centerline.shape or min(prediction.shape) <= 2 * radius:
        raise ValueError("Invalid diagnostic shapes")
    valid = np.zeros(prediction.shape, dtype=bool)
    valid[radius:-radius, radius:-radius] = True
    skeleton = skeletonize(prediction)
    covered = centerline & valid & (distance_transform_edt(~prediction) <= radius) if prediction.any() else np.zeros_like(valid)
    supported = skeleton & valid & (distance_transform_edt(~centerline) <= radius) if centerline.any() else np.zeros_like(valid)
    return {"centerline_pixels": int((centerline & valid).sum()),
            "covered_centerline_pixels": int(covered.sum()),
            "predicted_skeleton_pixels": int((skeleton & valid).sum()),
            "supported_skeleton_pixels": int(supported.sum()),
            "predicted_road_pixels": int((prediction & valid).sum()),
            "evaluation_pixels": int(valid.sum())}


def ratios(counts):
    def divide(a, b):
        return counts[a] / counts[b] if counts[b] else None
    return {"centerline_coverage_at_4px": divide("covered_centerline_pixels", "centerline_pixels"),
            "skeleton_support_at_4px": divide("supported_skeleton_pixels", "predicted_skeleton_pixels"),
            "predicted_positive_fraction": divide("predicted_road_pixels", "evaluation_pixels")}


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    root = Path("data/wildroad_validation")
    run = Path("runs/wildroad_transfer_pilot")
    output = Path("experiments/results/2026-12-07/wildroad_transfer_pilot")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("runs/mass_roads/full_1108/stage_2/best.pt")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Frozen model hash differs from the pilot plan")
    model = SegRoad(model_size="s").to("cuda")
    model.load_state_dict(torch.load(checkpoint, map_location="cuda")["model"])
    model.eval()
    records, previews = [], []
    for source in SOURCES:
        path = root / "raw" / f"{source}.jpg"
        graph_path = root / "graphs_json" / f"{source}.json"
        graph = json.loads(graph_path.read_text())
        with Image.open(path) as image:
            image = image.convert("RGB")
            top, left = center_origin(image.height, image.width)
            region = np.asarray(image.crop((left, top, left + 1024, top + 1024)))
            probability = np.empty((1024, 1024), dtype=np.float32)
            with torch.inference_mode():
                for row in range(0, 1024, 256):
                    for column in range(0, 1024, 256):
                        if time.monotonic() - started > 600:
                            raise TimeoutError("Pilot exceeded the declared ten minute limit")
                        y, x = top + row - 128, left + column - 128
                        patch = np.asarray(image.crop((x, y, x + 512, y + 512)), dtype=np.float32) / 255
                        tensor = torch.from_numpy(patch.transpose(2, 0, 1).copy()).unsqueeze(0).to("cuda")
                        logits, _ = model(tensor)
                        values = torch.sigmoid(logits)[0, 0].cpu().numpy()
                        probability[row:row + 256, column:column + 256] = values[128:384, 128:384]
        target = raster_graph(graph, top, left, 1024)
        counts = alignment_counts(probability >= .7, target)
        record = {"source": source, "top_row": top, "left_column": left,
                  "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "graph_sha256": hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                  **counts, **ratios(counts)}
        records.append(record)
        np.save(run / f"{source}_probability.npy", probability)
        previews.append((source, region, target, probability))
        print(json.dumps(record), flush=True)
    totals = {key: sum(row[key] for row in records) for key in counts}
    summary = {"checkpoint_sha256": MODEL_SHA, "threshold": .7, "sources": records,
               "dataset_revision": json.loads((root / "manifest.json").read_text())["revision"],
               "plan_sha256": hashlib.sha256(Path("experiments/2026-12-07_wildroad_pilot_plan.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "protocol": "Three predeclared validation center crops; 16 native 512 windows with 256 cores each; radius 4; no training or threshold selection",
               "scope": "Centerline alignment diagnostic, not IoU, APLS/TOPO, edge/path truth, precision or calibration evaluation",
               "pooled_counts": totals, "pooled_ratios": ratios(totals),
               "wall_seconds": time.monotonic() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
    for row, (source, region, target, probability) in enumerate(previews):
        axes[row, 0].imshow(region)
        axes[row, 0].contour(target, levels=[.5], colors=["red"], linewidths=.5)
        axes[row, 0].set_title(f"{source}: image + GT centerlines")
        axes[row, 1].imshow(probability, vmin=0, vmax=1, cmap="viridis")
        axes[row, 1].set_title("Frozen Massachusetts pixel score")
        axes[row, 2].imshow(probability >= .7, vmin=0, vmax=1, cmap="gray")
        axes[row, 2].set_title("Prediction, fixed threshold 0.7")
        for axis in axes[row]:
            axis.set_axis_off()
    figure.suptitle("Fixed WildRoad validation pilot / Guan et al., CC BY 4.0 / native center crops; not graph evaluation", fontsize=11)
    figure.savefig(output / "pilot_preview.jpg", dpi=120, pil_kwargs={"quality": 85})
    plt.close(figure)
    print(json.dumps(summary["pooled_ratios"]), flush=True)


if __name__ == "__main__":
    main()
