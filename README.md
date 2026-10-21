<h1 align="center">CARDIAG</h1>
<h3 align="center">A Multi-Center Dataset and Benchmark for SYNTAX Segmentation of Coronary Angiograms</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2607.22139"><img src="https://img.shields.io/badge/arXiv-2607.22139-b31b1b.svg" alt="arXiv"></a>
  <a href="https://zenodo.org/records/19958730"><img src="https://img.shields.io/badge/Dataset-Zenodo-1682D4.svg" alt="Zenodo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-see%20LICENSE-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.11-3776AB.svg" alt="Python 3.11">
</p>

## Highlights

- **24 architectures** benchmarked, from classic convnets to recent state-space vision models.
- **CARDIAG dataset**: multi-center, multi-label, with SYNTAX labels, binary / uncertainty / segmentation masks, intermediate frames and selected non-sensitive DICOM metadata.
- **Best single model**: ConvNeXt V2 encoder + DeepLab V3+ decoder, macro $F_1 = 0.456$. Ensembled with Mamba U-Net and FPN: $F_1 = 0.479$.
- Evaluation of calibration, leave-one-center-out generalization and data efficiency.

## Qualitative results

![Qualitative results](media/qualitative.png)

*Outputs of selected architectures (chosen to best show the differences) against the ground truth.*

## Dataset

The dataset is available on [Zenodo](https://zenodo.org/records/19958730).

## Quantitative results

### Architecture sweep

![Macro F1 across segments](media/per_segment.png)

*Macro F1 across segments.*

### Generalization

Leave-one-center-out cross-validation (macro F1, mean ± std):

| Hold-out Center | Training Size | Testing Size | Convnextv2 | Fpn | Segformer | Vmunet |
| --- | --- | --- | --- | --- | --- | --- |
| Center 1 | 606 | 39 | **0.539** ± 0.047 | **0.541** ± 0.054 | **0.466** ± 0.043 | 0.480 ± 0.048 |
| Center 2 | 279 | 366 | **0.380** ± 0.016 | **0.398** ± 0.017 | **0.367** ± 0.016 | **0.387** ± 0.015 |
| Center 3 | 497 | 148 | 0.472 ± 0.023 | 0.425 ± 0.024 | 0.428 ± 0.023 | 0.448 ± 0.024 |
| Center 4 | 564 | 81 | 0.458 ± 0.030 | 0.400 ± 0.032 | 0.406 ± 0.030 | 0.390 ± 0.032 |
| Center 5 | 634 | 11 | 0.488 ± 0.083 | 0.510 ± 0.059 | 0.459 ± 0.090 | **0.483** ± 0.090 |
| **Average** | - | - | 0.467 | 0.455 | 0.425 | 0.438 |

### Data efficiency

![Data efficiency](media/data_efficiency.png)

*Macro F1 across different training dataset fractions.*

## Reproduction

### Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:cvlab-ai/cardiag-benchmark.git
cd cardiag-benchmark
uv sync
uv pip install -e .
```

> [!NOTE]
> Using mmseg models might need some extra setup and hardcoding certain values in the package source.

Pretrained weights for the principal benchmark models are included in the dataset Zenodo record.

### Data

Download CARDIAG from [Zenodo](https://zenodo.org/records/19958730) and place it where the dataset configs expect it. Data preparation scripts live in `scripts/data/`.

### Training

```bash
./scripts/experiments/run_all.sh                    # architecture sweep
./scripts/experiments/run_centers_experiments.sh    # leave-one-center-out (generalization)
./scripts/experiments/run_data_efficiency.sh        # data efficiency
```

### Evaluation

Compute metrics for every checkpoint found under `checkpoints/`:

```bash
./scripts/evaluate_all.sh
```

Analysis notebooks (ablation, data efficiency, results) are in `notebooks/`.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{cardiag,
      title={CARDIAG: A Dense Segment Classification Benchmark of Deep Learning Architectures for Coronary Angiography},
      author={Dominik Bernard Lau and Hubert Malinowski and Jerzy Szyjut and Adam Brzeski and Tomasz Dziubich and Radosław Targoński and Tomasz Figatowski and Natalia Zielińska},
      year={2026},
      eprint={2607.22139},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.22139},
}
```
