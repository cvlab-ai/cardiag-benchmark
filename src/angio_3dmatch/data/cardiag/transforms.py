import numpy as np
import cv2
from pathlib import Path
from monai.transforms import MapTransform, Compose, ScaleIntensityd, ConcatItemsd, RandRotated, Rotate90d, Flipd, ToTensord, RandAdjustContrastd, RandGaussianNoised, Rand2DElasticd, RandZoomd
from ..arcade import ArterySideIndicatord
from ..vesselness import VesselnessFilterd
from .cardiag import LoadCARDIAGd


def get_transforms(stage: str = "train"):
    nodes = [
        LoadCARDIAGd(keys=["image", "label", "binary_mask"]),
        # Rotate90d(keys=["label", "binary_mask"], k=3, spatial_axes=(0, 1)),
        # Flipd(keys=["label", "binary_mask"], spatial_axis=1), 
    ]

    if stage == "train":
        nodes.extend([
            RandRotated(keys=["image", "label", "binary_mask"], range_x=0.3, prob=0.5, mode=["bilinear", "nearest", "nearest"]),
            Rand2DElasticd(keys=["image", "label", "binary_mask"], spacing=(40, 40), magnitude_range=(1, 1), prob=0.2, mode=["bilinear", "nearest", "nearest"]),
            RandAdjustContrastd(keys=["image"], prob=0.5, gamma=(0.7, 1.5)),
            RandGaussianNoised(keys=["image"], prob=0.2),
            RandZoomd(
                keys=["image", "label", "binary_mask"], prob=0.5, min_zoom=0.8, max_zoom=1.2,
                mode=["bilinear", "nearest", "nearest"], padding_mode="constant", constant_values=0
            )
        ])

    nodes.extend([
        ScaleIntensityd(keys=["image", "binary_mask"]),
        VesselnessFilterd(keys=["image"], filter_type="sato", sigmas=(1, 3), black_ridges=True),
        ArterySideIndicatord(keys=["side"], label_key="label", right_artery_ids=[1, 2, 3, 4, 5]),
        ToTensord(keys=["image", "image_vesselness", "side"]),
        ConcatItemsd(keys=["image", "image_vesselness", "side"], name="conditioned_input"),
        ToTensord(keys=["conditioned_input", "label", "image", "side", "binary_mask", "image_vesselness"])
    ])
    return Compose(nodes)
