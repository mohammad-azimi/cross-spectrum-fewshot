"""Run the FLIR-Aligned RGB-to-thermal few-shot benchmark."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import matplotlib
import numpy as np
import torch
import torchvision

from .calibration import SHOTS_PER_CLASS, evaluate_sweep, plot_sweep, summarize_sweep
from .data import CLASSES, CROP_SIZE, MIN_CROP_SIDE, make_splits
from .experiment import (METHODS, N_DRAWS, RIDGE_ALPHA, SHOTS, SUPPORT_SEED,
                         ResNetFeatures, encode_frames, evaluate, summarize)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary, path):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    styles = [("#556984", "o", "--"), ("#00685d", "s", "-"), ("#a95308", "^", ":")]
    for ax, metric, title in zip(axes, ("balanced_accuracy", "macro_f1"),
                                 ("Balanced accuracy", "Macro F1"), strict=True):
        for (method, label), (color, marker, linestyle) in zip(METHODS.items(), styles, strict=True):
            rows = [row for row in summary if row["method"] == method]
            ax.errorbar(SHOTS, [100 * row[f"{metric}_mean"] for row in rows],
                        yerr=[100 * row[f"{metric}_sd"] for row in rows], label=label,
                        marker=marker, linestyle=linestyle, color=color, capsize=3, linewidth=1.8)
        ax.set_title(title, loc="left", weight="semibold")
        ax.set_xticks(SHOTS)
        ax.set_xlabel("Labeled crops per class")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), frameon=False, ncol=3)
    fig.suptitle("Few-shot classification on held-out thermal crops", weight="bold", fontsize=14)
    fig.tight_layout(rect=(0.02, 0.12, 0.99, 0.93))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def write_baseline(stage, encoded, info):
    episodes, draws = evaluate(encoded["calibration"], encoded["support"], encoded["test"])
    summary = summarize(episodes)
    write_json(stage / "benchmark.json", {**info, "summary": summary})
    write_csv(stage / "episodes.csv", episodes)
    write_csv(stage / "support_draws.csv", draws)
    write_csv(stage / "summary.csv", summary)
    plot_results(summary, stage / "benchmark.png")
    for row in summary:
        accuracy = 100 * row["balanced_accuracy_mean"]
        variation = 100 * row["balanced_accuracy_sd"]
        print(f"{row['shots']:2d}-shot {row['method']:18s} balanced accuracy {accuracy:5.2f}% ± {variation:.2f}")


def write_calibration_sweep(stage, encoded, info, calibration_frames):
    print(f"Measuring {SHOTS_PER_CLASS}-shot transfer across calibration budgets", flush=True)
    episodes, subsets = evaluate_sweep(encoded["calibration"], encoded["support"], encoded["test"], calibration_frames)
    summary = summarize_sweep(episodes)
    write_json(stage / "benchmark.json", {**info, "experiment": "calibration_budget_sweep",
                                         "shots": [SHOTS_PER_CLASS], "summary": summary})
    write_json(stage / "calibration_subsets.json", subsets)
    write_csv(stage / "episodes.csv", episodes)
    write_csv(stage / "summary.csv", summary)
    plot_sweep(summary, stage / "calibration_budget.png")
    for row in summary:
        accuracy = 100 * row["balanced_accuracy_aligned_mean"]
        gain = 100 * row["balanced_accuracy_gain_mean"]
        print(f"{row['calibration_frames']:3d} calibration frames: {accuracy:.2f}% balanced accuracy ({gain:+.2f} pp)")


def benchmark(archive_path, output, device, batch_size, calibration_sweep=False):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists. Choose a new --output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open("rb") as handle:
        archive_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    print(f"Device: {device}" + (f" ({gpu})" if gpu else ""), flush=True)
    with ZipFile(archive_path) as archive:
        split = make_splits(archive)
        encoder = ResNetFeatures(device)
        encoded, counts = {}, {}
        for name, frames in split["frames"].items():
            print(f"Encoding {name}: {len(frames)} frames", flush=True)
            crops = encode_frames(archive, frames, encoder, batch_size, paired=name != "test")
            encoded[name] = crops
            labels = Counter(crops.labels)
            counts[name] = {"frames": len(frames), "crops": len(crops.labels),
                            "class_counts": {label: labels[i] for i, label in enumerate(CLASSES)}}
            print(f"{name}: {len(crops.labels)} crops", flush=True)

    info = {
        "dataset": "FLIR-Aligned (Zhang et al.)",
        "archive_sha256": archive_sha256,
        "held_out_source_split": "align_validation.txt",
        "classes": CLASSES,
        "data_counts": counts,
        "encoder": "torchvision ResNet-18 IMAGENET1K_V1, frozen, 512-D pooled features",
        "minimum_crop_side": MIN_CROP_SIDE,
        "encoder_input_side": CROP_SIZE,
        "support_seed": SUPPORT_SEED,
        "draws": N_DRAWS,
        "shots": SHOTS,
        "ridge_alpha": RIDGE_ALPHA,
        "device": str(device),
        "gpu": gpu,
        "batch_size": batch_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "benchmark"
        stage.mkdir()
        write_json(stage / "splits.json", split)
        if calibration_sweep:
            write_calibration_sweep(stage, encoded, info, split["frames"]["calibration"])
        else:
            write_baseline(stage, encoded, info)
        stage.rename(output)
    print(f"Results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Path to the FLIR-Aligned aligned.zip")
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0"), default="auto",
                        help="Auto uses CUDA when available")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--calibration-sweep", action="store_true", help="Compare paired calibration set sizes at 10 shots")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda:0" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    output = args.output or Path("runs/calibration_sweep" if args.calibration_sweep else "runs/baseline")
    try:
        benchmark(args.archive, output, torch.device(device), args.batch_size, args.calibration_sweep)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f"Benchmark stopped: {exc}\n")


if __name__ == "__main__":
    main()
