import argparse
import traceback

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help="Model architecture")
    args, unknown = parser.parse_known_args()
    
    arch = args.model
    variant = f"baseline_{arch}"
    variant_name = f"{variant}_cardiag"
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting {variant_name} in Python")
    print(f"{'='*60}\n")
    
    try:
        model_cfg = get_clean_config(arch)
        augmentation_cfg = AugmentationConfig()
        
        dm = CARDIAGDataModule(DATA_ROOT, cfg=augmentation_cfg)
        
        model = train_with_clearml(
            f"semantic_seg_cardiag ({variant})",
            GeoCoroModule(cfg=model_cfg),
            dm,
            trainer_args(),
            False
        )
        
        test(model, dm, log_name="ablation", log_version=variant_name)
        print(f"✅ Successfully finished {variant_name}")
        
    except Exception as e:
        print(f"❌ FAILED {variant_name}")
        print(traceback.format_exc())
        exit(1)