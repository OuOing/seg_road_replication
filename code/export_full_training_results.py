"""Export a clearly dated snapshot of full-source preparation and training."""

import hashlib
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

from export_research_results import artifact_hash


def read_history(run):
    records = {}
    pattern = re.compile(
        r"Epoch (\d+) \| train loss (\S+), IoU (\S+) \| val loss (\S+), IoU (\S+), "
        r"F1 (\S+), P (\S+), R (\S+), pred\+ (\S+), thr (\S+) \| time (\S+)s/(\S+)s"
    )
    names = ("train_loss", "train_iou", "validation_loss", "validation_iou", "validation_f1",
             "validation_precision", "validation_recall", "predicted_positive_ratio", "threshold",
             "train_seconds", "validation_seconds")
    for stage in ("stage_1", "stage_2"):
        path = run / f"{stage}.log"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("Epoch "):
                continue
            match = pattern.fullmatch(line)
            if match is None:
                raise ValueError(f"Unrecognized epoch log: {line}")
            epoch = int(match[1])
            metrics = {name: float(value) for name, value in zip(names, match.groups()[1:])}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("Nonfinite logged training metrics require inspection")
            records[stage, epoch] = {"stage": stage, "epoch": epoch, **metrics}
    return list(records.values())


def main():
    run = Path("runs/mass_roads/full_1108")
    source = Path("data/mass_roads_full")
    output = Path("experiments/results/2026-12-05/full_1108")
    output.mkdir(parents=True, exist_ok=True)
    files = []

    def copy(path, relative):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        files.append({"path": relative, "sha256": artifact_hash(destination)})

    for split in ("train", "valid", "test"):
        copy(source / "splits" / f"{split}.txt", f"{split}_sources.txt")
    for name in ("initialization.json", "data_audit.json", "source_statistics.json", "source_statistics.csv", "status.json",
                 "locked_model.json", "evaluation.json", "validation.csv", "test.csv", "cuda_execution_change.json",
                 "execution_events.jsonl", "automatic_gpu_recoveries.jsonl", "validation_tile_equivalence.json"):
        if (run / name).exists():
            copy(run / name, name)
    for stage in ("stage_1", "stage_2"):
        for name in (f"{stage}_command.json", f"{stage}.log"):
            if (run / name).exists():
                copy(run / name, name)
        if (run / stage / "stage_complete.json").exists():
            copy(run / stage / "stage_complete.json", f"{stage}_complete.json")
        if (run / stage / "best_model_only.json").exists():
            copy(run / stage / "best_model_only.json", f"{stage}_model_backup.json")
    for name in ("summary.json", "per_tile.csv"):
        if (run / "topology" / name).exists():
            copy(run / "topology" / name, f"topology/{name}")
    history = read_history(run)
    if history:
        history_path = output / "training_history.csv"
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        files.append({"path": history_path.name, "sha256": artifact_hash(history_path)})
        os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        passes = list(range(1, len(history) + 1))
        axes[0].plot(passes, [row["train_loss"] for row in history], label="Train")
        axes[0].plot(passes, [row["validation_loss"] for row in history], label="Validation")
        axes[0].set(xlabel="Completed epoch records", ylabel="Joint loss")
        axes[0].legend()
        axes[1].plot(passes, [row["validation_iou"] for row in history], marker="o", markersize=3)
        axes[1].set(xlabel="Completed epoch records", ylabel="Validation IoU at 0.5", ylim=(0, 1))
        transitions = [index + .5 for index in range(1, len(history)) if history[index]["stage"] != history[index - 1]["stage"]]
        for axis in axes:
            for transition in transitions:
                axis.axvline(transition, color="gray", linestyle="--")
        plot = output / "training_curve.png"
        figure.savefig(plot, dpi=160)
        plt.close(figure)
        files.append({"path": plot.name, "sha256": artifact_hash(plot)})
    manifest_bytes = (source / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    current_status = json.loads((run / "status.json").read_text())
    initialization = json.loads((run / "initialization.json").read_text())
    lines = ["# 全量训练运行快照", "",
             f"阶段为 `{current_status['phase']}`，完整训练已完成：{'是' if current_status['phase'] == 'complete' else '否'}。",
             "这是导出时的历史状态，不是后台实时页面。", "",
             f"训练原图 1108 张，训练图块 9972 个，验证原图 14 张，测试原图 49 张。初始化为{'随机初始化' if initialization['from_scratch'] else '已有检查点'}，种子 42。",
             f"已记录 {len(history)} 条完整 epoch 日志。指标来自四位小数日志；阶段二可以回到更早的最好权重。", "",
             "| 阶段 | 最好模型轮次 | 验证 IoU，阈值 0.5 |",
             "|---|---:|---:|"]
    for stage in ("stage_1", "stage_2"):
        path = run / stage / "best_model_only.json"
        if path.exists():
            backup = json.loads(path.read_text())
            value = backup.get("validation_metrics", {}).get("iou")
            formatted = f"{value:.4f}" if value is not None else "待导出"
            lines.append(f"| {stage} | {backup['epoch']} | {formatted} |")
    if (run / "evaluation.json").exists():
        evaluation = json.loads((run / "evaluation.json").read_text())
        lines.extend(["", f"最终验证集选定阈值为 {evaluation['threshold']}，测试 IoU 为 {evaluation['test']['iou']:.4f}、F1 为 {evaluation['test']['f1']:.4f}。"])
    else:
        lines.extend(["", "本轮最终测试评价尚未完成，不以验证分数代替测试分数。"])
    if (run / "topology/summary.json").exists():
        topology = json.loads((run / "topology/summary.json").read_text())
        lines.extend(["", f"同一锁定阈值下，clDice 为 {topology['cldice']:.4f}，双向局部骨架路径相似度为 {topology['bidirectional_path_similarity']:.4f}；后者不是官方 APLS/TOPO。"])
    if history:
        lines.extend(["", "![完整 epoch 记录的学习曲线](training_curve.png)"])
    lines.extend(["", "权重及完整优化器检查点保存在本地运行目录，不上传此结果目录。初始化与中断恢复限制见[完整训练计划](../../../2026-12-05_full_training_plan.md)。"])
    report = output / "run_summary.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files.append({"path": report.name, "sha256": artifact_hash(report)})
    snapshot = {"snapshot_unix": time.time(), "phase_at_snapshot": current_status["phase"],
                "training_complete": current_status["phase"] == "complete",
                "completed_epoch_records": len(history),
                "history_precision": "Epoch log metrics are rounded; raw logs retained. Later stage may resume an earlier best model.",
                "source_manifest_sha256_lf": hashlib.sha256(manifest_bytes).hexdigest(),
                "files": files, "hash_policy": "Text normalize CRLF to LF, as in export_research_results",
                "note": "A historical snapshot; data completion does not imply training completion. Weights and images stay local."}
    (output / "snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(files), "phase": current_status["phase"]}))


if __name__ == "__main__":
    main()
