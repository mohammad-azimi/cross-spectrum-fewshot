"""Encode paired crops and compare matched few-shot support draws."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import batched

import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

from .data import CLASSES, iter_crops

SHOTS = (1, 5, 10)
SUPPORT_SEED = 7
N_DRAWS = 30
RIDGE_ALPHA = 1.0
METHODS = {
    "rgb_direct": "RGB → thermal",
    "rgb_aligned": "RGB → thermal with ridge alignment",
    "thermal_reference": "Thermal → thermal reference",
}
METRICS = ("balanced_accuracy", "macro_f1")


def unit_rows(features):
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


class ResNetFeatures:
    def __init__(self, device):
        self.device = torch.device(device)
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.model = resnet18(weights=weights)
        self.model.fc = torch.nn.Identity()
        self.model.to(self.device).eval().requires_grad_(False)
        transforms = weights.transforms()
        self.mean = torch.tensor(transforms.mean, device=self.device)[None, :, None, None]
        self.std = torch.tensor(transforms.std, device=self.device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, images):
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        pixels = pixels.to(self.device, dtype=torch.float32) / 255.0
        features = self.model((pixels - self.mean) / self.std)
        return unit_rows(features.cpu().numpy())


@dataclass(frozen=True)
class EncodedCrops:
    thermal: np.ndarray
    rgb: np.ndarray | None
    labels: np.ndarray
    frames: list[str]
    boxes: list[tuple[int, int, int, int]]


def encode_frames(archive, frame_ids, encoder, batch_size, paired):
    thermal_chunks, rgb_chunks = [], []
    labels, frames, boxes = [], [], []
    for batch in batched(iter_crops(archive, frame_ids, paired), batch_size):
        thermal_chunks.append(encoder([crop.thermal for crop in batch]))
        if paired:
            rgb_chunks.append(encoder([crop.rgb for crop in batch]))
        labels.extend(crop.label for crop in batch)
        frames.extend(crop.frame for crop in batch)
        boxes.extend(crop.box for crop in batch)
    if not labels:
        raise ValueError("The split has no eligible object crops.")
    return EncodedCrops(np.concatenate(thermal_chunks), np.concatenate(rgb_chunks) if paired else None,
                        np.asarray(labels), frames, boxes)


def align_support(calibration, support_rgb, crop_indices=None):
    """Fit an affine RGB-to-thermal map on the selected paired calibration crops."""
    selection = slice(None) if crop_indices is None else crop_indices
    rgb = calibration.rgb[selection].astype(np.float64)
    thermal = calibration.thermal[selection].astype(np.float64)
    rgb_mean = rgb.mean(axis=0)
    thermal_mean = thermal.mean(axis=0)
    rgb -= rgb_mean
    thermal -= thermal_mean
    weights = np.linalg.solve(rgb.T @ rgb + RIDGE_ALPHA * np.eye(rgb.shape[1]), rgb.T @ thermal)
    return unit_rows(((support_rgb - rgb_mean) @ weights + thermal_mean).astype(np.float32))


def support_pools(support):
    by_label = [defaultdict(list) for _ in CLASSES]
    for index, (label, frame) in enumerate(zip(support.labels, support.frames, strict=True)):
        by_label[label][frame].append(index)
    for name, pool in zip(CLASSES, by_label, strict=True):
        if len(pool) < max(SHOTS):
            raise ValueError(f"Need at least {max(SHOTS)} support frames for {name}, got {len(pool)}.")
    return [list(pool.values()) for pool in by_label]


def draw_support(pools, rng):
    return np.array([[rng.choice(pool[index])
                      for index in rng.choice(len(pool), max(SHOTS), replace=False)] for pool in pools])


def draw_support_sets(support):
    pools = support_pools(support)
    rng = np.random.default_rng(SUPPORT_SEED)
    for _ in range(N_DRAWS):
        yield draw_support(pools, rng)


def scores(labels, predictions):
    count = len(CLASSES)
    matrix = np.bincount(labels * count + predictions, minlength=count * count).reshape(count, count)
    hits = np.diag(matrix)
    totals = matrix.sum(axis=1)
    balanced_accuracy = np.mean(hits / totals)
    macro_f1 = np.mean(2 * hits / (totals + matrix.sum(axis=0)))
    return {"balanced_accuracy": float(balanced_accuracy), "macro_f1": float(macro_f1)}


def prototype_scores(features, picked, test):
    prototypes = unit_rows(features[picked].mean(axis=1))
    predictions = np.argmax(test.thermal @ prototypes.T, axis=1)
    return scores(test.labels, predictions)


def evaluate(calibration, support, test):
    if len(np.unique(test.labels)) != len(CLASSES):
        raise ValueError("Held-out test crops must cover every class.")
    method_features = {
        "rgb_direct": support.rgb,
        "rgb_aligned": align_support(calibration, support.rgb),
        "thermal_reference": support.thermal,
    }
    episodes, draws = [], []
    for draw, picked in enumerate(draw_support_sets(support), start=1):
        for label, indices in enumerate(picked):
            for position, index in enumerate(indices, start=1):
                box = support.boxes[index]
                draws.append(dict(draw=draw, label=CLASSES[label], position=position,
                                  frame=support.frames[index], x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
        for shots in SHOTS:
            for method, features in method_features.items():
                result = prototype_scores(features, picked[:, :shots], test)
                episodes.append(dict(draw=draw, shots=shots, method=method, **result))
    return episodes, draws


def summarize(episodes):
    summary = []
    for shots in SHOTS:
        for method in METHODS:
            group = [row for row in episodes if row["shots"] == shots and row["method"] == method]
            stats = dict(shots=shots, method=method, draws=len(group))
            for metric in METRICS:
                values = np.array([row[metric] for row in group])
                stats[f"{metric}_mean"] = float(values.mean())
                stats[f"{metric}_sd"] = float(values.std(ddof=1))
            summary.append(stats)
    return summary
