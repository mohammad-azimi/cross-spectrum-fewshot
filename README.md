# Cross-Spectrum Few-Shot

Classify people, cars and bicycles in thermal road images using a few labeled crops per class. This experiment asks how well labels from a visible-light camera transfer to a thermal camera, and whether a learned RGB-to-thermal feature map improves that transfer.

## Experiment

All three methods use 512-dimensional features from the same frozen ImageNet ResNet-18. Each annotated crop keeps its aspect ratio inside a 128 × 128 input, with edge padding. Thermal grayscale is replicated across the three input channels. A prototype is the L2-normalized mean of its class features. Predictions use cosine similarity to the prototypes.

| Method | Support prototypes | Additional calibration |
| --- | --- | --- |
| RGB direct | Labeled visible-light crops | None |
| RGB aligned | Labeled visible-light crops mapped into thermal feature space | Ridge regression with an intercept and α = 1, fitted to separate paired RGB and thermal crops |
| Thermal reference | Labeled thermal versions of the same support objects | None |

The script reads `aligned.zip` directly. The tested archive has SHA-256 `1771794405fcbbb90a7d898845bfe551e3f3f52b5ffae7185a88cb8c356e74ff`. [FLIR-Aligned release](https://github.com/CalayZhou/Multispectral-Pedestrian-Detection-Resource/issues/6) · [ZIP mirror](https://huggingface.co/datasets/jsonhash/FLIR_aligned/resolve/main/aligned.zip?download=true)

Calibration and support come from the published training split. Sampling assigns 64-ID blocks to the two partitions, leaves an eight-ID guard near partition boundaries, and screens pairs across partitions with a 256-bit thermal difference hash. The full published validation split is held out as the test set. Object bounds are clipped to the images and duplicate boxes are removed. A retained crop has at least 12 pixels on each side before resizing.

The paired calibration crops use the published boxes. Class targets are unused by the ridge fit. Each of the 30 support draws samples up to ten objects from distinct frames within each class. The 1-, 5-, and 10-shot comparisons use nested prefixes of the same draw. Every method sees the same labeled support object IDs and the same held-out thermal queries. The mean and sample standard deviation describe variation over support draws on this fixed query set.

This benchmark covers three known classes and assumes access to annotated object boxes. The aligned variant also assumes access to a larger set of matched RGB and thermal crops. Frame IDs and image hashes provide overlap checks. Scene-level separation remains unverified.

## Run

Use Python 3.12 and keep `aligned.zip` outside the repository. The first run downloads the public ResNet-18 ImageNet weights into the PyTorch cache.

For a separate Windows CMD environment, install the CUDA 11.8 PyTorch build validated on a GTX 1060 in [Thermal Road Vision](https://github.com/mohammad-azimi/thermal-road-vision).

```bat
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m cross_spectrum_fewshot --archive "%USERPROFILE%\Downloads\aligned.zip" --device cuda:0 --output runs/gtx1060
```

An existing Python 3.12 environment with these dependencies can run the module from this project's root. Omit `--device` for automatic CUDA selection or use `--device cpu` for a CPU run. Use `--batch-size 32` to reduce GPU memory use. Each run writes to a new `--output` directory.

## Results

The CPU baseline is evaluated on 8,514 thermal crops from 1,013 held-out frames. The alignment fit uses 5,741 matched RGB and thermal crops from 768 training frames. Scores below are balanced accuracy percentages, with sample standard deviations across 30 draws in percentage points.

| Method | 1-shot | 5-shot | 10-shot |
| --- | ---: | ---: | ---: |
| RGB direct | 47.83 ± 8.19 | 63.87 ± 6.18 | 69.13 ± 4.68 |
| RGB aligned | 51.70 ± 10.28 | 67.01 ± 5.58 | 70.91 ± 5.04 |
| Thermal reference | 50.23 ± 10.02 | 66.56 ± 6.86 | 70.16 ± 5.69 |

Ridge alignment improved mean balanced accuracy by 1.79 percentage points at 10 shots, using the unrounded scores. The corresponding macro F1 scores were 60.27% for RGB direct, 63.43% for RGB aligned and 63.52% for the thermal reference.

![Balanced accuracy and macro F1 across the three few-shot settings](results/baseline/benchmark.png)

Aggregate scores, per-draw scores, selected support boxes and exact frame IDs are in the [baseline results](results/baseline/).

### Windows CUDA reproduction

A Windows run on an NVIDIA GeForce GTX 1060 evaluated 8,514 thermal crops from the same 1,013 held-out frames. All nine balanced accuracy means and sample standard deviations matched the CPU baseline to two decimal places.

See the [CUDA run metadata](results/gtx1060/benchmark.json), [summary CSV](results/gtx1060/summary.csv) and [benchmark chart](results/gtx1060/benchmark.png).

### Calibration data budget

This experiment keeps the 10 labeled crops per class, 30 support draws, and held-out thermal queries fixed while changing how many paired frames are available to fit the ridge map. Five permutations from a fixed random seed provide nested groups of 32, 128, and 384 frames. Each fit uses every eligible matched crop from its selected frames. The original 768-frame fit uses one fixed set.

| Paired frames | Matched crop pairs | Balanced accuracy | Change vs. direct RGB (pp) | Macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 225–247 | 68.34% | −0.79 | 62.27% |
| 128 | 904–1,012 | 70.05% | +0.92 | 62.98% |
| 384 | 2,785–2,915 | 70.83% | +1.70 | 63.50% |
| 768 | 5,741 | 70.91% | +1.79 | 63.43% |

The direct RGB baseline scored 69.13% balanced accuracy and 60.27% macro F1. At 128 frames, each of the five calibration subsets improved mean balanced accuracy, with gains from 0.48 to 1.33 percentage points. The mean score using 384 frames was 0.09 percentage points below the full-budget score.

![Paired calibration budget and changes in balanced accuracy and macro F1](results/calibration_sweep/calibration_budget.png)

Run the same experiment from Windows CMD with the project's CUDA environment.

```bat
.\.venv\Scripts\python.exe -m cross_spectrum_fewshot --archive "%USERPROFILE%\Downloads\aligned.zip" --device cuda:0 --calibration-sweep --output runs/calibration_gtx1060
```

The [calibration results](results/calibration_sweep/) include the ordered frame subsets, scores for each support draw, and the gain over direct RGB transfer. The plot's bars span the smallest and largest mean gains across the five subsets at each sampled budget.

The Windows run on an NVIDIA GeForce GTX 1060 reproduced the balanced accuracy means and gains over direct RGB at all four calibration budgets to two decimal places. [CUDA run metadata](results/gtx1060/calibration_sweep/benchmark.json) · [Calibration summary CSV](results/gtx1060/calibration_sweep/summary.csv)

## References

- Heng Zhang et al., [Multispectral Fusion for Object Detection with Cyclic Fuse-and-Refine Blocks](https://arxiv.org/abs/2009.12664), ICIP 2020. Dataset and aligned crops.
- Jake Snell, Kevin Swersky, Richard S. Zemel, [Prototypical Networks for Few-Shot Learning](https://proceedings.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html), NeurIPS 2017. Prototype-based classification.
