"""Measure RGB-to-thermal transfer as the paired calibration set grows."""

from collections import defaultdict

import matplotlib
import numpy as np

from .data import CLASSES
from .experiment import METRICS, N_DRAWS, SHOTS, align_support, draw_support_sets, prototype_scores

FRAME_BUDGETS = (32, 128, 384)
SUBSET_REPEATS = 5
SUBSET_SEED = 19
SHOTS_PER_CLASS = max(SHOTS)


def evaluate_sweep(calibration, support, test, calibration_frames):
    if len(np.unique(test.labels)) != len(CLASSES):
        raise ValueError("Held-out test crops must cover every class.")
    if len(calibration_frames) <= max(FRAME_BUDGETS):
        raise ValueError("The sweep needs more available frames than its largest sampled budget.")

    rng = np.random.default_rng(SUBSET_SEED)
    subsets = [rng.permutation(calibration_frames)[:max(FRAME_BUDGETS)].tolist()
               for _ in range(SUBSET_REPEATS)]
    plan = [(budget, repeat, frames[:budget]) for budget in FRAME_BUDGETS
            for repeat, frames in enumerate(subsets, start=1)]
    plan.append((len(calibration_frames), 1, calibration_frames))

    picks = list(draw_support_sets(support))
    direct = [prototype_scores(support.rgb, picked, test) for picked in picks]
    thermal = [prototype_scores(support.thermal, picked, test) for picked in picks]
    crop_frames = np.asarray(calibration.frames)
    episodes = []
    for budget, repeat, frames in plan:
        indices = np.flatnonzero(np.isin(crop_frames, frames))
        if indices.size == 0:
            raise ValueError(f"No paired crops in calibration subset {repeat} at {budget} frames.")
        aligned = align_support(calibration, support.rgb, crop_indices=indices)
        for draw, picked in enumerate(picks):
            aligned_scores = prototype_scores(aligned, picked, test)
            row = dict(calibration_frames=budget, calibration_subset=repeat,
                       calibration_crop_pairs=len(indices), support_draw=draw + 1)
            for metric in METRICS:
                direct_value = direct[draw][metric]
                row[f"{metric}_direct"] = direct_value
                row[f"{metric}_thermal"] = thermal[draw][metric]
                row[f"{metric}_aligned"] = aligned_scores[metric]
                row[f"{metric}_gain"] = aligned_scores[metric] - direct_value
            episodes.append(row)

    manifest = {
        "seed": SUBSET_SEED,
        "sampled_frame_budgets": FRAME_BUDGETS,
        "sampled_subsets_per_budget": SUBSET_REPEATS,
        "ordered_subset_frames": subsets,
        "full_calibration_frames": calibration_frames,
    }
    return episodes, manifest


def summarize_sweep(episodes):
    groups = defaultdict(lambda: defaultdict(list))
    for row in episodes:
        groups[row["calibration_frames"]][row["calibration_subset"]].append(row)

    summary = []
    for budget, subsets in sorted(groups.items()):
        rows = [row for subset in subsets.values() for row in subset]
        counts = [row["calibration_crop_pairs"] for row in rows]
        stats = dict(calibration_frames=budget, crop_pairs_min=min(counts), crop_pairs_max=max(counts),
                     calibration_subsets=len(subsets), support_draws_per_subset=N_DRAWS)
        for metric in METRICS:
            for method in ("direct", "thermal", "aligned"):
                stats[f"{metric}_{method}_mean"] = float(np.mean([row[f"{metric}_{method}"] for row in rows]))
            subset_gains = [np.mean([row[f"{metric}_gain"] for row in subset]) for subset in subsets.values()]
            stats[f"{metric}_gain_mean"] = float(np.mean(subset_gains))
            stats[f"{metric}_gain_min"] = float(min(subset_gains))
            stats[f"{metric}_gain_max"] = float(max(subset_gains))
        summary.append(stats)
    return summary


def plot_sweep(summary, path):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    budgets = [row["calibration_frames"] for row in summary]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharex=True)
    for ax, metric, title in zip(axes, METRICS, ("Balanced accuracy", "Macro F1"), strict=True):
        means = 100 * np.array([row[f"{metric}_gain_mean"] for row in summary])
        lows = 100 * np.array([row[f"{metric}_gain_min"] for row in summary])
        highs = 100 * np.array([row[f"{metric}_gain_max"] for row in summary])
        ax.axhline(0, color="#556984", linestyle="--", linewidth=1)
        ax.errorbar(budgets, means, yerr=[np.maximum(0, means - lows), np.maximum(0, highs - means)],
                    color="#00685d", marker="o", linewidth=1.8, capsize=4)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(budgets)
        ax.set_xlabel("Paired calibration frames")
        ax.set_ylabel("Change vs. direct RGB (pp)")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Calibration data and {SHOTS_PER_CLASS}-shot thermal classification", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
