import torch
from pathlib import Path
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, ConcatItemsd, 
    RandRotated, ToTensord, EnsureChannelFirstd, MapTransform,
    Rotate90d, Flipd, GaussianSmoothD
)
from .arcade import LoadARCADECOCOd, ArterySideIndicatord, CORONARY_20_IDS


class ManualGrayscale(MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key]
            if img.shape[0] == 3:  
                d[key] = 0.2989 * img[0:1] + 0.5870 * img[1:2] + 0.1140 * img[2:3]
        return d

def get_transforms(data_dir: Path, stage: str = "train"):
    ann_path = (data_dir / "dataset_phase_1/segmentation_dataset/seg_train/annotations/seg_train.json" 
                if stage == "train" else 
                data_dir / "dataset_phase_1/segmentation_dataset/seg_val/annotations/seg_val.json")

    nodes = [
        LoadARCADECOCOd(keys=["label", "binary_mask"], 
                        annotation_file=str(ann_path), 
                        target_segments=CORONARY_20_IDS),
        
        Rotate90d(keys=["label", "binary_mask"], k=3, spatial_axes=(0, 1)),
        Flipd(keys=["label", "binary_mask"], spatial_axis=1), 
        
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        ManualGrayscale(keys=["image"]), 
        ScaleIntensityd(keys=["image", "binary_mask"]),
        ArterySideIndicatord(
            keys=["side"],
            label_key="label",
            right_artery_ids=[1, 2, 3, 4, 20, 21]
        ),
        ConcatItemsd(keys=["image", "binary_mask", "side"], name="conditioned_input"),
    ]

    # if stage == "train":
    #     nodes.append(GaussianSmoothD(keys=["label"], sigma=1.0))
    nodes.append(ToTensord(keys=["conditioned_input", "label", "image", "side", "binary_mask"]))
    return Compose(nodes)

def get_train_transforms(data_dir: Path):
    return get_transforms(data_dir, "train")


def get_val_transforms(data_dir: Path):
    return get_transforms(data_dir, "val")
