import torch
import numpy as np
from monai.transforms import MapTransform
from skimage.filters import frangi, sato

class VesselnessFilterd(MapTransform):
    def __init__(self, keys, filter_type="frangi", sigmas=(1, 2, 3), black_ridges=False):
        super().__init__(keys)
        self.filter_type = filter_type
        self.sigmas = sigmas
        self.black_ridges = black_ridges

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key]
            
            is_tensor = isinstance(img, torch.Tensor)
            img_np = img.cpu().numpy() if is_tensor else img
            
            vessel_map = np.zeros_like(img_np)
            
            for c in range(img_np.shape[0]):
                if self.filter_type == "frangi":
                    vessel_map[c] = frangi(
                        img_np[c], 
                        sigmas=self.sigmas, 
                        black_ridges=self.black_ridges
                    )
                elif self.filter_type == "sato":
                    vessel_map[c] = sato(
                        img_np[c], 
                        sigmas=self.sigmas, 
                        black_ridges=self.black_ridges
                    )
            
            if vessel_map.max() > 0:
                vessel_map = vessel_map / vessel_map.max()
                
            out_key = f"{key}_vesselness"
            d[out_key] = vessel_map
            
        return d