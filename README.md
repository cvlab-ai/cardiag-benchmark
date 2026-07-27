# CARDIAG: A Dense Segment Classification Benchmark of Deep Learning Architectures for Coronary Angiography

## Abstract

> Accurate pixel-level classification of coronary angiograms is critical for cardiovascular disease assessment, yet the field lacks standardized evaluation protocols.
> In this work we demonstrate a new benchmark for the assessment of deep learning models which densely classify pixels of
> coronary angiograms to one of SYNTAX classes (or background). The evaluation covers 24 distinct architectures starting with classic convnets to recent state-space-based vision algorithms. We release CARDIAG - a multi-center, multi-label dataset which we carefully split to reliably compute metrics, accounting for diameter error, overlap, centerline quality and calibration. The data contains SYNTAX labels, binary, uncertainty and segmentation masks as well as intermediate frames together with the selected non-sensitive DICOM metadata. 
> From the multitude of algorithms, we nominate ConvNeXt V2 encoder with DeepLab V3 Plus decoder as the best performing, achieving macro $F_1=0.456$, which we then ensemble with Mamba U-Net and Feature Pyramid Network, for an increased $F_1=0.479$. We demonstrate all the architectures to be well calibrated and determine the generalization of the top 5 methods, together with the data efficiency of these architectures.
> We highlight the importance of both high-resolution and low-resolution features in encoding. We also demonstrate the model correctness in the context of patient demographic, vessel sides and projection angle configurations.
> Overall the released benchmark allows for future studies to robustly and rigorously assess the proposals, not only for SYNTAX segmentation, but lesion detection and many more.

## Dataset

The dataset is available on [Zenodo](https://zenodo.org/records/19958730).

## Benchmarks - architecture sweep

![alt text](media/per_segment.png)
**Figure 1**: Macro f1 across segments


## Benchmark - generalization

**Table 1**: leave-one-center-out cross-validation

| Hold-out Center | Training Size | Testing Size | Convnextv2 | Fpn | Segformer | Vmunet |
| --- | --- | --- | --- | --- | --- | --- |
| Center 1 | 606 | 39 | **0.539** ± 0.047 | **0.541** ± 0.054 | **0.466** ± 0.043 | 0.480 ± 0.048 |
| Center 2 | 279 | 366 | **0.380** ± 0.016 | **0.398** ± 0.017 | **0.367** ± 0.016 | **0.387** ± 0.015 |
| Center 3 | 497 | 148 | 0.472 ± 0.023 | 0.425 ± 0.024 | 0.428 ± 0.023 | 0.448 ± 0.024 |
| Center 4 | 564 | 81 | 0.458 ± 0.030 | 0.400 ± 0.032 | 0.406 ± 0.030 | 0.390 ± 0.032 |
| Center 5 | 634 | 11 | 0.488 ± 0.083 | 0.510 ± 0.059 | 0.459 ± 0.090 | **0.483** ± 0.090 |
| **Average** | - | - | 0.467 | 0.455 | 0.425 | 0.438 |

## Benchmark - data efficiency

![Data efficiency](media/data_efficiency.png)

**Figure 1**: Macro f1 across different training dataset fractions.

## Demos
![alt text](media/qualitative.png)

**Figure 2**: Comparison of outputs of selected architectures - the architectures were selected to best demonstrate differences.

## Running

**Dependencies**

```
uv sync
uv pip install -e .
```

*Note: using mmseg models might need some more setup & hardcoding certain values in package source.*

**Running training**

```
./scripts/experiments/run_all.sh                    # architecture sweep
./scripts/experiments/run_centers_experiments.sh    # leave-one-center-out (generalization)
./scripts/experiments/run_data_efficiency.sh        # data efficiency
```

**Evaluation of all architectures**

```
./scripts/evaluate_all.sh
```

## References

If you find any of these useful please cite

```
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

