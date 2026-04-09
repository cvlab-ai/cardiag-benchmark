import numpy as np
import torch
import torchvision.transforms.functional as TF

from monai.transforms import MapTransform, RandomizableTransform, Compose, ScaleIntensityd, ConcatItemsd, RandRotated, Rotate90d, Flipd, ToTensord, RandAdjustContrastd, RandGaussianNoised, Rand2DElasticd, RandZoomd
from ..arcade import ArterySideIndicatord
from ..vesselness import VesselnessFilterd
from .cardiag import LoadCARDIAGd
from dataclasses import dataclass


class RandPhysicsBackgroundMixd(RandomizableTransform, MapTransform):
    def __init__(self, keys, prob=0.5, alpha_range=(0.4, 1.0), allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.alpha_range = alpha_range
        self.alpha = 1.0

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        self.alpha = self.R.uniform(self.alpha_range[0], self.alpha_range[1])

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        img = d[self.keys[0]]
        bg = d[self.keys[1]]
        mask = d[self.keys[2]]

        mask_bin = (mask > 0).astype(np.float32)
        new_img = bg * (1.0 - mask_bin) + (img * self.alpha + bg * (1.0 - self.alpha)) * mask_bin
        d[self.keys[0]] = new_img.astype(np.float32)
        
        return d

class RandFourierStyleMixd(RandomizableTransform, MapTransform):
    def __init__(self, keys, style_key="intermediate_frames", prob=0.5, beta_range=(0.01, 0.08), alpha_range=(0.5, 1.0), allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.style_key = style_key
        self.beta_range = beta_range
        self.alpha_range = alpha_range
        self.beta = 0.0
        self.alpha = 1.0
        self.frame_idx = 0

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        
        self.beta = self.R.uniform(self.beta_range[0], self.beta_range[1])
        self.alpha = self.R.uniform(self.alpha_range[0], self.alpha_range[1])
        
        if data is not None and self.style_key in data:
            num_frames = data[self.style_key].shape[0]
            self.frame_idx = self.R.randint(0, num_frames)
        else:
            self.frame_idx = 0

    def __call__(self, data):
        d = dict(data)
        
        self.randomize(d)
        if not self._do_transform:
            return d

        if self.style_key not in d:
            if not self.allow_missing_keys:
                raise KeyError(f"Missing style key: '{self.style_key}' in data dictionary.")
            return d

        style_frames = d[self.style_key]
        style_img = style_frames[self.frame_idx : self.frame_idx + 1]

        for key in self.key_iterator(d):
            target_img = d[key]
            
            is_numpy = isinstance(target_img, np.ndarray)
            if is_numpy:
                target_img = torch.from_numpy(target_img)
                style_img_t = torch.from_numpy(style_img)
            else:
                style_img_t = style_img.clone() if torch.is_tensor(style_img) else torch.from_numpy(style_img)

            orig_dtype = target_img.dtype
            target_f = target_img.to(torch.float32)
            style_f = style_img_t.to(torch.float32)

            fft_target = torch.fft.fft2(target_f, dim=(-2, -1))
            fft_style = torch.fft.fft2(style_f, dim=(-2, -1))

            fft_target_shifted = torch.fft.fftshift(fft_target, dim=(-2, -1))
            fft_style_shifted = torch.fft.fftshift(fft_style, dim=(-2, -1))

            amp_target = torch.abs(fft_target_shifted)
            pha_target = torch.angle(fft_target_shifted)
            amp_style = torch.abs(fft_style_shifted)

            _, h, w = target_img.shape
            
            Y, X = torch.meshgrid(torch.arange(h, device=target_f.device), 
                                  torch.arange(w, device=target_f.device), 
                                  indexing='ij')
            c_h, c_w = h / 2.0, w / 2.0
            dist_sq = (Y - c_h)**2 + (X - c_w)**2
            sigma_sq = max((h * self.beta)**2, 1e-5)
            mask = torch.exp(-dist_sq / (2 * sigma_sq))
            mask = mask.unsqueeze(0).expand_as(amp_target)
            
            blend_factor = mask * self.alpha
            amp_mixed = amp_target * (1.0 - blend_factor) + amp_style * blend_factor

            fft_mixed_shifted = amp_mixed * torch.exp(1j * pha_target)
            fft_mixed = torch.fft.ifftshift(fft_mixed_shifted, dim=(-2, -1))
            augmented_img = torch.real(torch.fft.ifft2(fft_mixed, dim=(-2, -1)))
            
            if orig_dtype == torch.uint8:
                augmented_img = torch.clamp(augmented_img, 0, 255)
            else:
                augmented_img = torch.clamp(augmented_img, target_img.min(), target_img.max())
            
            augmented_img = augmented_img.to(orig_dtype)

            if is_numpy:
                augmented_img = augmented_img.numpy()
            d[key] = augmented_img
        return d


class RandEraseUnannotatedDistalsd(RandomizableTransform, MapTransform):
    def __init__(self, keys, prob=0.5, allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)

    def randomize(self, data=None):
        super().randomize(None)

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        
        if not self._do_transform or "bg" not in d or "uncertainty" not in d:
            return d
            
        img = d[self.keys[0]]
        bg = d["bg"]
        unc_mask = d["uncertainty"]

        is_numpy = isinstance(img, np.ndarray)
        
        if is_numpy:
            bg_np = bg.numpy() if torch.is_tensor(bg) else bg
            unc_np = unc_mask.numpy() if torch.is_tensor(unc_mask) else unc_mask
            
            unc_bin = (unc_np > 0).astype(np.float32)
            new_img = img * (1.0 - unc_bin) + bg_np * unc_bin
            d[self.keys[0]] = new_img.astype(img.dtype)
        else:
            bg_t = torch.as_tensor(bg, device=img.device)
            unc_t = torch.as_tensor(unc_mask, device=img.device)
            
            unc_bin = (unc_t > 0).to(torch.float32)
            new_img = img * (1.0 - unc_bin) + bg_t * unc_bin
            d[self.keys[0]] = new_img.to(img.dtype)
            
        return d
    

class RandAnatomicalBranchEraserd(RandomizableTransform, MapTransform):
    def __init__(self, keys=["image", "label", "binary_mask"], prob=0.5, max_branches_to_drop=2):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)
        self.max_branches = max_branches_to_drop
        self.branches_to_drop = []

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        num_drop = self.R.randint(1, self.max_branches + 1)
        self.branches_to_drop = [self.R.randint(1, 27) for _ in range(num_drop)]

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform or "bg" not in d:
            return d
        img = d["image"]
        bg = d["bg"]
        label = d["label"]
        bin_mask = d["binary_mask"]

        erase_mask = torch.zeros_like(bin_mask)
        for b_idx in self.branches_to_drop:
            if b_idx < label.shape[0]:
                erase_mask = torch.logical_or(erase_mask, label[b_idx:b_idx+1] > 0)
        
        erase_mask_f = erase_mask.to(img.dtype)
        d["image"] = img * (1.0 - erase_mask_f) + bg * erase_mask_f
        for b_idx in self.branches_to_drop:
            if b_idx < label.shape[0]:
                d["label"][b_idx] = 0.0
        new_fg = torch.sum(d["label"][1:], dim=0, keepdim=True)
        d["label"][0] = (new_fg == 0).to(d["label"].dtype)
        d["binary_mask"] = (new_fg > 0).to(bin_mask.dtype)

        return d



class RandRespiratoryMotionShiftd(RandomizableTransform, MapTransform):
    def __init__(self, keys=["image"], prob=0.5, max_shift_pixels=25):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)
        self.max_shift = max_shift_pixels
        self.shift_x = 0
        self.shift_y = 0

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        # Randomly pick X and Y shifts (e.g., -25 to +25 pixels)
        self.shift_x = self.R.randint(-self.max_shift, self.max_shift + 1)
        self.shift_y = self.R.randint(-self.max_shift, self.max_shift + 1)

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform or "bg" not in d or "dsa" not in d:
            return d

        bg = d["bg"]
        dsa = d["dsa"]

        bg_t = bg if torch.is_tensor(bg) else torch.from_numpy(bg)
        dsa_t = dsa if torch.is_tensor(dsa) else torch.from_numpy(dsa)
        shifted_bg = TF.affine(bg_t, angle=0.0, translate=[self.shift_x, self.shift_y], scale=1.0, shear=0.0)

        new_img = shifted_bg + dsa_t
        new_img = torch.clamp(new_img, 0.0, 1.0)
        
        d["image"] = new_img.numpy() if isinstance(d["image"], np.ndarray) else new_img
        return d

class RandTemporalFlowGradientd(RandomizableTransform, MapTransform):
    def __init__(self, keys=["image"], prob=0.5, style_key="intermediate_frames", allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.style_key = style_key
        self.gradient_center = 0.5
        self.steepness = 10.0
        self.frame_idx = 0

    def randomize(self, data=None):
        super().randomize(None)
        if not self._do_transform:
            return
        self.gradient_center = self.R.uniform(0.3, 0.8)
        self.steepness = self.R.uniform(5.0, 20.0)
        if data is not None and self.style_key in data:
            num_frames = data[self.style_key].shape[0]
            self.frame_idx = self.R.randint(0, num_frames)
        else:
            self.frame_idx = 0

    def __call__(self, data):
        d = dict(data)
        self.randomize(d)
        if not self._do_transform or self.style_key not in d:
            return d

        peak_img = d["image"]
        washin_frames = d[self.style_key]
        washin_img = washin_frames[self.frame_idx : self.frame_idx + 1]

        is_numpy = isinstance(peak_img, np.ndarray)
        peak_t = torch.from_numpy(peak_img) if is_numpy else peak_img
        washin_t = torch.from_numpy(washin_img) if isinstance(washin_img, np.ndarray) else washin_img

        _, h, w = peak_t.shape

        y_coords = torch.linspace(0.0, 1.0, steps=h, device=peak_t.device)
        y_coords = y_coords.view(1, h, 1).expand(1, h, w)
        gradient_mask = 1.0 - torch.sigmoid(self.steepness * (y_coords - self.gradient_center))
        blended = peak_t * gradient_mask + washin_t * (1.0 - gradient_mask)

        d["image"] = blended.numpy() if is_numpy else blended
        return d

@dataclass
class AugmentationConfig:
    use_physmix: bool = False
    use_fftmix: bool = False
    use_umaskerase: bool = False
    use_segmentcut: bool = False
    use_temporalflow: bool = False
    use_respiratory: bool = False


def get_transforms(stage: str = "train", cfg: AugmentationConfig = AugmentationConfig()):
    nodes = [
        LoadCARDIAGd(keys=["image", "label", "binary_mask"]),
        # Rotate90d(keys=["label", "binary_mask"], k=3, spatial_axes=(0, 1)),
        # Flipd(keys=["label", "binary_mask"], spatial_axis=1), 
    ]

    if stage == "train":
        nodes.extend([
            RandRotated(keys=["image", "label", "binary_mask"], range_x=0.3, prob=0.5, mode=["bilinear", "nearest", "nearest"]),
            Rand2DElasticd(keys=["image", "label", "binary_mask"], spacing=(40, 40), magnitude_range=(1, 1), prob=0.2, mode=["bilinear", "nearest", "nearest"]),
        ])
        if cfg.use_physmix:
            nodes.append(
                RandPhysicsBackgroundMixd(keys=["image", "bg", "binary_mask"], prob=0.5, alpha_range=(0.4, 0.9))
            )
        if cfg.use_fftmix:
            nodes.append(
                RandFourierStyleMixd(keys=["image", "bg", "binary_mask"], prob=0.5, beta_range=(0.01, 0.08))
            )
        if cfg.use_umaskerase:
            nodes.append(
                RandEraseUnannotatedDistalsd(keys=["image"], prob=0.5)
            )
        if cfg.use_segmentcut:
            nodes.append(
                RandAnatomicalBranchEraserd()
            )
        if cfg.use_temporalflow:
            nodes.append(
                RandTemporalFlowGradientd()
            )
        if cfg.use_respiratory:
            nodes.append(
                RandRespiratoryMotionShiftd()
            )
        nodes.extend([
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
        ToTensord(keys=["image", "image_vesselness", "side", "bg"]),
    ])
    return Compose(nodes)
