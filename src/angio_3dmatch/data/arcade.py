import numpy as np
import torch
import json

from pycocotools.coco import COCO
from monai.transforms import MapTransform
from monai.data import Dataset
from monai.data import MetaTensor
from pathlib import Path


ANATOMY_GROUPS = {
    "RCA": [1, 2, 3, 4, 5],
    "Main_Left": [6],
    "LAD": [7, 8, 9, 10],
    "LCX": [11, 12, 13, 14],
    "Left_Distals": [9, 10, 12, 13, 14, 16, 17]
}


class LoadARCADECOCOd(MapTransform):
    def __init__(self, keys, annotation_file):
        super().__init__(keys)
        self.coco = COCO(annotation_file)
        
        self.category_to_channel = {
            # copy: 1, 2, 3, 4
            1: 1, 2: 2, 3: 3, 4: 4,
            # merge: 20, 21, 22, 23
            20: 5, 21: 5, 22: 5, 23: 5,
            # copy: 5, 6, 7, 8
            5: 6, 6: 7, 7: 8, 8: 9,
            # merge: 9, 10
            9: 10, 10: 10,
            # merge: 11, 12
            11: 11, 12: 11,
            # copy: 13, 14
            13: 12, 14: 13,
            # merge: 15, 24
            15: 14, 24: 14,
            # copy: 16
            16: 15,
            19: 16,
            # merge: 17, 18, 25
            17: 17, 18: 17, 25: 17
        }
        
        self.num_classes = max(self.category_to_channel.values()) + 1

        print("\n--- Custom Segment Mapping ---")
        for cat_id, ch_idx in self.category_to_channel.items():
            cat_name = self.coco.loadCats([cat_id])[0]['name'] if cat_id in self.coco.getCatIds() else "Unknown"
            print(f"COCO ID: {cat_id:2d} ({cat_name}) -> Mask Channel: {ch_idx}")
        print(f"Total Output Channels: {self.num_classes} (Including Background)")
        print("------------------------------\n")

    def __call__(self, data):
        d = dict(data)
        image_id = d["image_id"]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)

        label_tensor = torch.zeros((self.num_classes, 512, 512)) 
        binary_mask = torch.zeros((1, 512, 512))

        for ann in anns:
            cat_id = ann['category_id']
            if cat_id in self.category_to_channel:
                mask = self.coco.annToMask(ann)
                mask = torch.from_numpy(mask).float()
                target_idx = self.category_to_channel[cat_id]
                label_tensor[target_idx] = torch.maximum(label_tensor[target_idx], mask)
                binary_mask = torch.maximum(binary_mask, mask.unsqueeze(0))
        label_tensor[0] = 1.0 - binary_mask.squeeze(0)

        d["label"] = label_tensor
        d["binary_mask"] = binary_mask
        return d
    

class ARCADEInstanceDataset(Dataset):
    def __init__(self, data_dir: Path, ann_path: Path, stage: str, transform=None):

        self.data_dir = Path(data_dir)
        self.ann_path = Path(ann_path)
        self.samples = self._load_coco_samples()
        super().__init__(data=self.samples, transform=transform)

    def _load_coco_samples(self):
        if not self.ann_path.exists():
            raise FileNotFoundError(f"Missing annotation: {self.ann_path}")
            
        with open(self.ann_path) as f:
            data = json.load(f)
        
        img_dir = self.data_dir / "images"
        
        return [
            {
                "image_id": img["id"], 
                "image": str(img_dir / img["file_name"])
            } 
            for img in data["images"]
        ]


class ArterySideIndicatord(MapTransform):
    def __init__(self, keys, right_artery_ids, label_key):
        super().__init__(keys)
        self.label_key = label_key
        self.right_artery_ids = right_artery_ids

    def __call__(self, data):
        d = dict(data)
        label = d[self.label_key]
        img = d["image"]
        
        is_right = False
        for rid in self.right_artery_ids:
            if torch.any(label[rid] > 0):
                is_right = True
                break

        fill_value = 1.0 if is_right else 0.0
        
        side_tensor = torch.full((1, *img.shape[1:]), fill_value, dtype=img.dtype, device=img.device)
        
        if isinstance(img, MetaTensor):
            side_tensor = MetaTensor(side_tensor, meta=img.meta)
        
        for key in self.keys:
            d[key] = side_tensor
        
        return d
