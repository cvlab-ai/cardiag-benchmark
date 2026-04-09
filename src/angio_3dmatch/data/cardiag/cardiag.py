import numpy as np
import cv2
from pathlib import Path
from monai.transforms import MapTransform


import numpy as np
import cv2
from pathlib import Path
from monai.transforms import MapTransform

class LoadCARDIAGd(MapTransform):
    def __init__(self, keys, num_classes=27, num_intermediates=3):
        super().__init__(keys)
        self.num_classes = num_classes

        self.class_map = {
            # copy
            "01": 1, "02": 2, "03": 3, "04": 4,
            # merge
            "16": 5, "16a": 5, "16b": 5, "16c": 5,
            # copy
            "05": 6, "06": 7, "07": 8, "08": 9,
            # merge
            "09": 10, "09a": 10,
            # copy
            "11": 11, "12": 12,
            # merge
            "12a": 13, "12b": 13,
            # copy
            "13": 14,
            # merge
            "14": 15, "14a": 15, "14b": 15
        }
        self.class_map = {
            # RCA
            "01": 1, "02":2, "03": 3, "04": 4, 
            "16": 5, "16a": 6, "16b": 7, "16c": 8,
            # LCA
            "05": 9, 
            # LAD
            "06": 10, "07": 11, "08": 12, "09": 13, "09a": 14, "10": 15, "10a": 16, "11": 17, "12": 18, "12a": 19, "12b": 20,
            "13": 21, "14": 22, "14a": 23, "14b": 24, "15": 25,
            # OTHER
            "catheter": 26,
        }
        self.num_intermediates = num_intermediates

    def __call__(self, data):
        d = dict(data)
        dir_path = Path(d["dir_path"])
        
        img = cv2.imread(str(dir_path / "img.png"), cv2.IMREAD_GRAYSCALE)
        d["image"] = np.expand_dims(img, 0).astype(np.float32) / 255.0 # [1, H, W]
        
        bg = cv2.imread(str(dir_path / "background.png"), cv2.IMREAD_GRAYSCALE)
        d["bg"] = np.expand_dims(bg, 0).astype(np.float32) / 255.0 # [1, H, W]

        unc = cv2.imread(str(dir_path / "uncertainty.png"), cv2.IMREAD_GRAYSCALE)
        d["uncertainty"] = np.expand_dims(unc, 0).astype(np.float32) / 255.0

        bin_path = dir_path / "binary.png"
        if bin_path.exists():
            bin_mask = cv2.imread(str(bin_path), cv2.IMREAD_GRAYSCALE)
        else:
            bin_mask = np.zeros_like(img)
        d["binary_mask"] = np.expand_dims(bin_mask > 0, 0).astype(np.float32)
        
        label = np.zeros((self.num_classes, img.shape[0], img.shape[1]), dtype=np.float32)
        
        for mask_file in dir_path.glob("*.png"):
            name = mask_file.stem
            if name in self.class_map:
                idx = self.class_map[name]
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                current_channel = label[idx] > 0
                new_mask = mask > 0
                label[idx] = np.logical_or(current_channel, new_mask).astype(np.float32)
        fg_mask = np.sum(label[1:], axis=0)
        label[0] = (fg_mask == 0).astype(np.float32)
        import torch
        d["label"] = torch.from_numpy(label)
        d["dsa"] = d["image"] - d["bg"]

        kf_dir = dir_path / "other_keyframes"
        if kf_dir.exists():
            kf_paths = list(kf_dir.glob("*.png"))
            kf_paths = sorted(kf_paths, key=lambda x: int(x.stem))
            
            if len(kf_paths) > 0:
                indices = np.linspace(0, len(kf_paths) - 1, self.num_intermediates, dtype=int)
                
                frames = []
                for idx in indices:
                    f_img = cv2.imread(str(kf_paths[idx]), cv2.IMREAD_GRAYSCALE)
                    frames.append(f_img)
                
                d["intermediate_frames"] = np.stack(frames, axis=0).astype(np.float32) / 255.0
                
                mid_idx = len(frames) // 2
                d["intermediate_img"] = np.expand_dims(frames[mid_idx], 0).astype(np.float32) / 255.0
            else:
                self._apply_fallback_frames(d)
        return d
    def _apply_fallback_frames(self, d):
        d["intermediate_frames"] = np.repeat(d["image"], self.num_intermediates, axis=0)
        d["intermediate_img"] = d["image"].copy()
        raise UserWarning("calling _apply_fallback_frames")
