import gc
import torch
import traceback
import time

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

DATA_ROOT = "data/stratified/clean"
MAX_RETRIES = 3

VARIANTS = {}

for arch in [
        "unet", 
        "attention_unet", 
        "segresnet", 
        "deeplab", 
        "swinunetr", 
        "segformer", 
        "mednext",
        "deeplabv3plus",
        "convnext_deeplab",
        "convnextv2_deeplab",
        "pspnet",
        "fpn",
        "upernet",
        "convnext_upernet",
        "convnext_fpn",
        "xrayvision_unet",
        "radimagenet_deeplab",
        "nnunet",
        "mask2former",
        "replknet_deeplab",
        "segnext",
        "convnextv2_hamburger",
        "replknet_hamburger"
]:
    VARIANTS[f"baseline_{arch}"] = (get_clean_config(arch), AugmentationConfig())


for variant, (model_cfg, augmentation_cfg) in VARIANTS.items():
    variant_name = f"{variant}_cardiag"
    
    success = False
    attempt = 0
    
    while not success and attempt < MAX_RETRIES:
        attempt += 1
        print(f"\n{'='*60}")
        print(f"🚀 Starting {variant_name} (Attempt {attempt}/{MAX_RETRIES})")
        print(f"{'='*60}\n")
        
        try:
            dm = CARDIAGDataModule(DATA_ROOT, cfg=augmentation_cfg)
            
            model = train_with_clearml(
                f"semantic_seg_cardiag ({variant})",
                GeoCoroModule(cfg=model_cfg),
                dm,
                trainer_args()
            )
            
            test(model, dm, log_name="ablation", log_version=variant_name)
            success = True 
            print(f"✅ Successfully finished {variant_name}")
            
        except Exception as e:
            print(f"❌ FAILED {variant_name} on attempt {attempt}")
            print(traceback.format_exc())

            if 'model' in locals():
                del model
            if 'dm' in locals():
                del dm
                
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            if attempt < MAX_RETRIES:
                print(f"⏳ Waiting 10 seconds before retrying...")
                time.sleep(10)
            else:
                print(f"⏭️ Skipping {variant_name} after {MAX_RETRIES} failed attempts. Moving to next model.")
