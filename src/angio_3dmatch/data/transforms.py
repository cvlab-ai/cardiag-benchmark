import torch
from pathlib import Path
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, ConcatItemsd, 
    RandRotated, ToTensord, EnsureChannelFirstd, MapTransform,
    Rotate90d, Flipd
)
from .arcade import LoadARCADECOCOd

CORONARY_20_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21]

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
        ConcatItemsd(keys=["image", "binary_mask"], name="conditioned_input"),
    ]

    nodes.append(ToTensord(keys=["conditioned_input", "label", "image", "binary_mask"]))
    return Compose(nodes)

def get_train_transforms(data_dir: Path):
    return get_transforms(data_dir, "train")


def get_val_transforms(data_dir: Path):
    return get_transforms(data_dir, "val")
