import copy

from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test

def get_clean_config(model_name: str) -> GeoCoroConfig:
    return GeoCoroConfig(
        model_name=model_name,
        in_use_dsa=False, in_use_bg=False, in_use_vesselness=False, in_use_side=False, in_use_coords=False,
        prior_hierarchical_bgs=False, prior_topo_cldice=False, 
        prior_shape_boundary=False, prior_spatial_adj=False,
        use_ema=True, use_small_loss_trick=False, use_mixup=False
    )

VARIANTS = {}

# for arch in [ "convnextv2_deeplab", "xrayvision_unet"]:
#     VARIANTS[f"baseline_{arch}"] = (get_clean_config(arch), AugmentationConfig())
arch = "convnext_deeplab"

VARIANTS[f"{arch}_respiratory"] = (get_clean_config(arch), AugmentationConfig(use_respiratory=True))
VARIANTS[f"{arch}_segmentcut"] = (get_clean_config(arch), AugmentationConfig(use_segmentcut=True))
VARIANTS[f"{arch}_temporalflow"] = (get_clean_config(arch), AugmentationConfig(use_temporalflow=True))
VARIANTS[f"{arch}_umaskerase"] = (get_clean_config(arch), AugmentationConfig(use_umaskerase=True))
VARIANTS[f"{arch}_fftmix"] = (get_clean_config(arch), AugmentationConfig(use_fftmix=True))
VARIANTS[f"{arch}_physmix"] = (get_clean_config(arch), AugmentationConfig(use_physmix=True))


VARIANTS[f"{arch}_augmentations"] = (get_clean_config(arch), AugmentationConfig(True, True, True, True, True, True))


for variant, (model_cfg, augmentation_cfg) in VARIANTS.items():
    variant_name = f"{variant}_cardiag"
    dm = CARDIAGDataModule("data/stratified/clean", cfg=augmentation_cfg)
    
    model = train_with_clearml(
        f"semantic_seg_cardiag ({variant})",
        GeoCoroModule(cfg=model_cfg),
        dm,
        trainer_args()
    )
    test(model, dm, log_name="ablation", log_version=variant_name)