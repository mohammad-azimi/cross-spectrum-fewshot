"""Read aligned road images and construct disjoint experiment partitions."""

from bisect import bisect_left
from dataclasses import dataclass
from io import BytesIO
import random
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("person", "car", "bicycle")
SPLIT_SEED = 42
BLOCK_SIZE = 64
GUARD_IDS = 8
MAX_HASH_DISTANCE = 4
SUPPORT_FRAMES = 400
CALIBRATION_FRAMES = 768
MIN_CROP_SIDE = 12
CROP_SIZE = 128


@dataclass(frozen=True)
class Crop:
    frame: str
    label: int
    box: tuple[int, int, int, int]
    thermal: np.ndarray
    rgb: np.ndarray | None


def frame_number(key):
    return int(key.split("_")[1])


def read_split(archive, name):
    keys = archive.read(f"align/align_{name}.txt").decode("utf-8").split()
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"Expected unique frame IDs in the published {name} split.")
    return sorted(keys, key=frame_number)


def image_from_zip(archive, key, modality):
    filename = f"{key}.jpeg" if modality == "thermal" else f"{key.removesuffix('_PreviewData')}_RGB.jpg"
    expected_mode = "L" if modality == "thermal" else "RGB"
    with Image.open(BytesIO(archive.read(f"align/JPEGImages/{filename}"))) as image:
        if image.mode != expected_mode:
            raise ValueError(f"Expected {expected_mode} pixels in {filename}, got {image.mode}.")
        return image.copy()


def difference_hash(image):
    pixels = np.asarray(image.resize((17, 16), Image.Resampling.BILINEAR))
    return int.from_bytes(np.packbits(pixels[:, :-1] > pixels[:, 1:]).tobytes(), "big")


def select_frames(archive, keys, blocked_hashes, limit=None):
    frames, hashes = [], []
    skipped = 0
    for key in keys:
        signature = difference_hash(image_from_zip(archive, key, "thermal"))
        if any((signature ^ other).bit_count() <= MAX_HASH_DISTANCE for other in blocked_hashes):
            skipped += 1
            continue
        frames.append(key)
        hashes.append(signature)
        if len(frames) == limit:
            break
    if not frames or (limit is not None and len(frames) < limit):
        raise ValueError(f"Too few usable frames after duplicate filtering: {len(frames)}.")
    return sorted(frames, key=frame_number), hashes, skipped


def near_test_id(frame_id, test_numbers):
    index = bisect_left(test_numbers, frame_id - GUARD_IDS)
    return index < len(test_numbers) and test_numbers[index] <= frame_id + GUARD_IDS


def make_splits(archive):
    train = read_split(archive, "train")
    test = read_split(archive, "validation")
    if set(train).intersection(test):
        raise ValueError("Published split files share frame IDs.")

    test_numbers = [frame_number(key) for key in test]
    eligible = [key for key in train if not near_test_id(frame_number(key), test_numbers)]
    blocks = sorted({frame_number(key) // BLOCK_SIZE for key in eligible})
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(blocks)
    support_blocks = set(blocks[:len(blocks) // 3])
    support_candidates, calibration_candidates = [], []
    for key in eligible:
        number = frame_number(key)
        if number // BLOCK_SIZE in support_blocks:
            support_candidates.append(key)
            continue
        first = (number - GUARD_IDS) // BLOCK_SIZE
        last = (number + GUARD_IDS) // BLOCK_SIZE
        if all(block not in support_blocks for block in range(first, last + 1)):
            calibration_candidates.append(key)
    rng.shuffle(support_candidates)
    rng.shuffle(calibration_candidates)

    test, test_hashes, _ = select_frames(archive, test, [])
    support, support_hashes, support_skipped = select_frames(
        archive, support_candidates, test_hashes, SUPPORT_FRAMES
    )
    calibration, _, calibration_skipped = select_frames(
        archive, calibration_candidates, test_hashes + support_hashes, CALIBRATION_FRAMES
    )
    return {
        "split_seed": SPLIT_SEED,
        "numeric_block_size": BLOCK_SIZE,
        "numeric_guard_ids": GUARD_IDS,
        "thermal_dhash_max_distance": MAX_HASH_DISTANCE,
        "published_train_frames": len(train),
        "train_frames_near_test_skipped": len(train) - len(eligible),
        "calibration_candidates_near_support_blocks_skipped": (
            len(eligible) - len(calibration_candidates) - len(support_candidates)
        ),
        "thermal_duplicates_skipped_during_sampling": {
            "support": support_skipped, "calibration": calibration_skipped
        },
        "support_blocks": sorted(support_blocks),
        "frames": {"calibration": calibration, "support": support, "test": test},
    }


def read_boxes(archive, key, width, height):
    root = ElementTree.fromstring(archive.read(f"align/Annotations/{key}.xml"))
    size = int(root.findtext("size/width")), int(root.findtext("size/height"))
    if size != (width, height):
        raise ValueError(f"Image and annotation dimensions differ for {key}.")
    seen = set()
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in CLASSES:
            continue
        x1, y1, x2, y2 = (
            int(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax")
        )
        box = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        label = CLASSES.index(name)
        if min(box[2] - box[0], box[3] - box[1]) >= MIN_CROP_SIDE and (label, box) not in seen:
            seen.add((label, box))
            yield label, box


def crop_pixels(image, box):
    crop = ImageOps.contain(image.crop(box), (CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    extra_y, extra_x = CROP_SIZE - crop.height, CROP_SIZE - crop.width
    return np.pad(np.asarray(crop.convert("RGB")),
                  ((extra_y // 2, extra_y - extra_y // 2),
                   (extra_x // 2, extra_x - extra_x // 2), (0, 0)), mode="edge")


def iter_crops(archive, keys, paired):
    for key in keys:
        thermal = image_from_zip(archive, key, "thermal")
        rgb = image_from_zip(archive, key, "rgb") if paired else None
        if rgb is not None and rgb.size != thermal.size:
            raise ValueError(f"Visible and thermal image dimensions differ for {key}.")
        for label, box in read_boxes(archive, key, *thermal.size):
            yield Crop(key, label, box, crop_pixels(thermal, box),
                       crop_pixels(rgb, box) if rgb is not None else None)
