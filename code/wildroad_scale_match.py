"""One predeclared physical-FOV diagnostic, reusing the fixed pilot labels."""

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from model import SegRoad
from wildroad_transfer_pilot import MODEL_SHA, alignment_counts, raster_graph, ratios


def context_box(top, left, image_height, image_width):
    y, x = top - 321, left - 321
    if min(y, x) < 0 or y + 1667 > image_height or x + 1667 > image_width:
        raise ValueError("Declared physical context exceeds image bounds")
    return x, y, x + 1667, y + 1667


def restore_region(probability):
    if probability.shape != (512, 512):
        raise ValueError("Expected a 512-square probability map")
    restored = np.asarray(Image.fromarray(probability.astype(np.float32)).resize((1667, 1667), Image.Resampling.BILINEAR))
    return restored[321:1345, 321:1345].copy()


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    root = Path("data/wildroad_validation")
    output = Path("experiments/results/2026-12-07/wildroad_scale_match")
    run = Path("runs/wildroad_scale_match")
    output.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    previous = json.loads(Path("experiments/results/2026-12-07/wildroad_transfer_pilot/summary.json").read_text())
    checkpoint = Path("runs/mass_roads/full_1108/stage_2/best.pt")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == MODEL_SHA
    model = SegRoad(model_size="s").to("cuda")
    model.load_state_dict(torch.load(checkpoint, map_location="cuda")["model"])
    model.eval()
    records, previews = [], []
    for old in previous["sources"]:
        source, top, left = old["source"], old["top_row"], old["left_column"]
        path = root / "raw" / f"{source}.jpg"
        graph_path = root / "graphs_json" / f"{source}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == old["image_sha256"]
        assert hashlib.sha256(graph_path.read_bytes()).hexdigest() == old["graph_sha256"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            box = context_box(top, left, image.height, image.width)
            patch = np.asarray(image.crop(box).resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            rgb = np.asarray(image.crop((left, top, left + 1024, top + 1024)))
        if time.monotonic() - started > 600:
            raise TimeoutError("Declared ten minute limit exceeded")
        with torch.inference_mode():
            tensor = torch.from_numpy(patch.transpose(2, 0, 1).copy()).unsqueeze(0).to("cuda")
            logits, _ = model(tensor)
            probability = restore_region(torch.sigmoid(logits)[0, 0].cpu().numpy())
        target = raster_graph(json.loads(graph_path.read_text()), top, left, 1024)
        counts = alignment_counts(probability >= .7, target)
        assert counts["centerline_pixels"] == old["centerline_pixels"]
        np.save(run / f"{source}_probability.npy", probability)
        records.append({"source": source, "top_row": top, "left_column": left,
                        "context_box_xyxy": box, **counts, **ratios(counts),
                        "previous_native_coverage": old["centerline_coverage_at_4px"]})
        previews.append((source, rgb, target, probability))
    totals = {key: sum(row[key] for row in records) for key in counts}
    summary = {"checkpoint_sha256": MODEL_SHA, "threshold": .7, "native_context_side": 1667,
               "input_side": 512, "native_gsd_m": .3, "training_input_gsd_m": 500 / 512,
               "actual_matched_input_gsd_m": 1667 * .3 / 512,
               "sources": records, "pooled_counts": totals, "pooled_ratios": ratios(totals),
               "plan_sha256_lf": hashlib.sha256(Path("experiments/2026-12-07_scale_match_plan.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "scope": "Follow-up developmental diagnosis on same three ROIs; scale, context and interpolation change together; not independent generalization or calibration evidence",
               "compute_seconds_before_plot": time.monotonic() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
    for index, (source, rgb, target, probability) in enumerate(previews):
        axes[index, 0].imshow(rgb)
        axes[index, 0].contour(target, levels=[.5], colors=["red"], linewidths=.5)
        axes[index, 0].set_title(f"{source}: same ROI + GT")
        axes[index, 1].imshow(probability, vmin=0, vmax=1, cmap="viridis")
        axes[index, 1].set_title("Physical-FOV-matched score")
        axes[index, 2].imshow(probability >= .7, vmin=0, vmax=1, cmap="gray")
        axes[index, 2].set_title("Same threshold 0.7; no training")
        for axis in axes[index]:
            axis.set_axis_off()
    figure.suptitle("Exploratory matched-FOV pilot / WildRoad, Guan et al., CC BY 4.0 / not graph evaluation", fontsize=11)
    figure.savefig(output / "preview.jpg", dpi=120, pil_kwargs={"quality": 85})
    plt.close(figure)
    print(json.dumps(summary["pooled_ratios"]))


if __name__ == "__main__":
    main()
