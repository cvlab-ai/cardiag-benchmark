import numpy as np
import torch
from pycocotools.coco import COCO
from monai.transforms import MapTransform
import json
from pathlib import Path
from monai.data import Dataset


class LoadARCADECOCOd(MapTransform):
    def __init__(self, keys, annotation_file, target_segments):
        super().__init__(keys)
        self.coco = COCO(annotation_file)
        self.target_segments = target_segments

    def __call__(self, data):
        d = dict(data)
        image_id = d["image_id"]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)

        label_tensor = torch.zeros((20, 512, 512))
        binary_mask = torch.zeros((1, 512, 512))

        for ann in anns:
            cat_id = ann['category_id']
            if cat_id in self.target_segments:
                mask = self.coco.annToMask(ann)
                mask = torch.from_numpy(mask).unsqueeze(0)
                
                idx = self.target_segments.index(cat_id)
                label_tensor[idx] = torch.maximum(label_tensor[idx], mask.float())
                binary_mask = torch.maximum(binary_mask, mask.float())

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
