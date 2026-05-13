# CARDIAG: A Dense Segment Classification Benchmark of Deep Learning Architectures for Coronary Angiography

## Abstract

> Accurate pixel-level classification of coronary angiograms is critical for cardiovascular disease assessment, yet the field lacks standardized evaluation protocols.
> In this work we demonstrate a new benchmark for the assessment of deep learning models which densely classify pixels of
> coronary angiograms to one of SYNTAX classes (or background). The evaluation covers 24 distinct architectures starting with classic convnets to recent state-space-based vision algorithms. We release CARDIAG - a multi-center, multi-label dataset which we carefully split to reliably compute metrics, accounting for diameter error, overlap, centerline quality and calibration. The data contains SYNTAX labels, binary, uncertainty and segmentation masks as well as intermediate frames together with the selected non-sensitive DICOM metadata. 
> From the multitude of algorithms, we nominate ConvNeXt V2 encoder with DeepLab V3 Plus decoder as the best performing, achieving macro $F_1=0.456$, which we then ensemble with Mamba U-Net and Feature Pyramid Network, for an increased $F_1=0.479$. We demonstrate all the architectures to be well calibrated and determine the generalization of the top 5 methods, together with the data efficiency of these architectures.
> We highlight the importance of both high-resolution and low-resolution features in encoding. We also demonstrate the model correctness in the context of patient demographic, vessel sides and projection angle configurations.
> Overall the released benchmark allows for future studies to robustly and rigorously assess the proposals, not only for SYNTAX segmentation, but lesion detection and many more.

## Dataset

The dataset is available on Zenodo at [TODO](todo).

## Benchmarks - architecture sweep

![alt text](media/per_segment.png)
**Figure 1**: Macro f1 across segments


## Benchmark - generalization

**Table 1**: leave-one-center-out cross-validation

| Hold-out Clinical Center | Training Set Size | Testing Set Size | Convnextv2                     | Fpn                            | Segformer                      | Vmunet                         |
| ------------------------ | ----------------: | ---------------: | ------------------------------ | ------------------------------ | ------------------------------ | ------------------------------ |
| Center 1                 |               641 |                4 | $\mathbf{0.534}_{{\pm 0.079}}$ | $0.507_{{\pm 0.145}}$          | $\mathbf{0.482}_{{\pm 0.079}}$ | $0.463_{{\pm 0.101}}$          |
| Center 2                 |               524 |              121 | $0.425_{{\pm 0.026}}$          | $0.427_{{\pm 0.027}}$          | $0.399_{{\pm 0.026}}$          | $0.420_{{\pm 0.026}}$          |
| Center 3                 |               546 |               99 | $0.465_{{\pm 0.031}}$          | $0.402_{{\pm 0.032}}$          | $0.413_{{\pm 0.029}}$          | $0.430_{{\pm 0.028}}$          |
| Center 4                 |               611 |               34 | $0.396_{{\pm 0.047}}$          | $0.415_{{\pm 0.059}}$          | $0.382_{{\pm 0.046}}$          | $0.419_{{\pm 0.061}}$          |
| Center 5                 |               499 |              146 | $0.474_{{\pm 0.025}}$          | $0.390_{{\pm 0.024}}$          | $0.401_{{\pm 0.024}}$          | $0.425_{{\pm 0.026}}$          |
| Center 6                 |               598 |               47 | $\mathbf{0.366}_{{\pm 0.037}}$ | $\mathbf{0.376}_{{\pm 0.036}}$ | $\mathbf{0.375}_{{\pm 0.037}}$ | $\mathbf{0.394}_{{\pm 0.041}}$ |
| Center 7                 |               497 |              148 | $0.474_{{\pm 0.024}}$          | $0.404_{{\pm 0.022}}$          | $0.419_{{\pm 0.022}}$          | $0.424_{{\pm 0.024}}$          |
| Center 8                 |               634 |               11 | $0.493_{{\pm 0.069}}$          | $0.450_{{\pm 0.074}}$          | $0.454_{{\pm 0.099}}$          | $0.471_{{\pm 0.085}}$          |
| Center 9                 |               610 |               35 | $0.531_{{\pm 0.049}}$          | $\mathbf{0.515}_{{\pm 0.056}}$ | $0.468_{{\pm 0.051}}$          | $\mathbf{0.495}_{{\pm 0.053}}$ |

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
TODO ARXIV
```

