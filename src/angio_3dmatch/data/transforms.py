import torch
from pathlib import Path
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, ConcatItemsd, 
    RandRotated, ToTensord, EnsureChannelFirstd, MapTransform,
    Rotate90d, Flipd, GaussianSmoothD, RandAdjustContrastd, RandGaussianNoised, Rand2DElasticd, RandZoomd
)
from .arcade import LoadARCADECOCOd, ArterySideIndicatord
from .vesselness import VesselnessFilterd


class ManualGrayscale(MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key]
            if img.shape[0] == 3:  
                d[key] = 0.2989 * img[0:1] + 0.5870 * img[1:2] + 0.1140 * img[2:3]
        return d

def get_transforms(data_dir: Path, stage: str = "train"):
    if stage == "train":
        ann_path = data_dir / "dataset_phase_1/segmentation_dataset/seg_train/annotations/seg_train.json"
    elif stage == "test":
        ann_path = data_dir / "dataset_final_phase/test_case_segmentation/annotations/instances_default.json"
    else:
        ann_path = data_dir / "dataset_phase_1/segmentation_dataset/seg_val/annotations/seg_val.json"

    nodes = [
        LoadARCADECOCOd(keys=["label", "binary_mask"], 
                        annotation_file=str(ann_path)),
        
        # Initial orientation fix
        Rotate90d(keys=["label", "binary_mask"], k=3, spatial_axes=(0, 1)),
        Flipd(keys=["label", "binary_mask"], spatial_axis=1), 
        
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
    ]

    if stage == "train":
        nodes.extend([
            RandRotated(keys=["image", "label", "binary_mask"], range_x=0.3, prob=0.5, mode=["bilinear", "nearest", "nearest"]),
            Rand2DElasticd(keys=["image", "label", "binary_mask"], spacing=(40, 40), magnitude_range=(1, 1), prob=0.2, mode=["bilinear", "nearest", "nearest"]),
            RandAdjustContrastd(keys=["image"], prob=0.5, gamma=(0.7, 1.5)),
            RandGaussianNoised(keys=["image"], prob=0.2),
            RandZoomd(
                keys=["image", "label", "binary_mask"],
                prob=0.5,
                min_zoom=0.8,
                max_zoom=1.2,
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="constant", 
                constant_values=0
            )
        ])


    nodes.extend([
        ManualGrayscale(keys=["image"]), 
        ScaleIntensityd(keys=["image", "binary_mask"]),
        VesselnessFilterd(keys=["image"], filter_type="sato", sigmas=(1, 3), black_ridges=True),
        ArterySideIndicatord(
            keys=["side"],
            label_key="label",
            right_artery_ids=[1, 2, 3, 4, 5]
        ),
        ToTensord(keys=["image", "image_vesselness", "side"]),
        ConcatItemsd(keys=["image", "image_vesselness", "side"], name="conditioned_input"),
        ToTensord(keys=["conditioned_input", "label", "image", "side", "binary_mask", "image_vesselness"])
    ])
    return Compose(nodes)

def get_train_transforms(data_dir: Path):
    return get_transforms(data_dir, "train")


def get_val_transforms(data_dir: Path):
    return get_transforms(data_dir, "val")


def get_test_transforms(data_dir: Path):
    return get_transforms(data_dir, "test")
