import numpy as np
import torch
from pycocotools.coco import COCO
from monai.transforms import MapTransform
import json
from pathlib import Path
from monai.data import Dataset
from monai.data import MetaTensor


CORONARY_20_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 20, 21, 24, 25]


class LoadARCADECOCOd(MapTransform):
    def __init__(self, keys, annotation_file, target_segments):
        super().__init__(keys)
        self.coco = COCO(annotation_file)
        self.target_segments = target_segments

        print("\n--- COCO Category Mapping ---")
        categories = self.coco.loadCats(self.coco.getCatIds())
        self.category_map = {cat['id']: cat['name'] for cat in categories}
        for cat_id, cat_name in self.category_map.items():
            print(f"Category ID: {cat_id}  ->  Name: {cat_name}")
        print("-----------------------------\n")


    def __call__(self, data):
        d = dict(data)
        image_id = d["image_id"]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)

        label_tensor = torch.zeros((21, 512, 512)) 
        binary_mask = torch.zeros((1, 512, 512))

        for ann in anns:
            cat_id = ann['category_id']
            if cat_id in self.target_segments:
                mask = self.coco.annToMask(ann)
                mask = torch.from_numpy(mask).float()
                idx = self.target_segments.index(cat_id) + 1 
                label_tensor[idx] = torch.maximum(label_tensor[idx], mask)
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
            if rid in CORONARY_20_IDS:
                idx = CORONARY_20_IDS.index(rid)
                if torch.any(label[idx] > 0):
                    is_right = True
                    break

        fill_value = 1.0 if is_right else 0.0
        
        side_tensor = torch.full((1, *img.shape[1:]), fill_value, dtype=img.dtype, device=img.device)
        
        if isinstance(img, MetaTensor):
            side_tensor = MetaTensor(side_tensor, meta=img.meta)
        
        for key in self.keys:
            d[key] = side_tensor
        
        return d
