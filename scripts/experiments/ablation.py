import copy

from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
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
ARCHITECTURES= [ "convnextv2_deeplab", "xrayvision_unet"]

# ARCHITECTURES = ["swinunetr", "segformer", "unet", "deeplab", "mednext"]
GO_TO_ARCHS = ["convnext_deeplab"]

# GO_TO_ARCHS = ["deeplab"]
# ==========================================
# FAZA 1: BASELINES (Wszystkie architektury)
# ==========================================
for arch in ARCHITECTURES:
    VARIANTS[f"baseline_{arch}"] = get_clean_config(arch)

for arch in GO_TO_ARCHS:
    cfg_unc_head = get_clean_config(arch)
    cfg_unc_head.use_uncertainty_head = True
    VARIANTS[f"{arch}_only_unc_head"] = cfg_unc_head

    cfg_physmix = get_clean_config(arch)
    cfg_physmix.use_physics_bg_mix = True
    VARIANTS[f"{arch}_physmix"] = cfg_physmix

# ==========================================
# FAZA 2: LOSS PRIORS ABLATION (MedNeXt & DeepLab)
# ==========================================
# for arch in GO_TO_ARCHS:
    # cfg_bgs = get_clean_config(arch)
    # cfg_bgs.prior_hierarchical_bgs = True
    # VARIANTS[f"{arch}_only_bgs"] = cfg_bgs

    # cfg_cldice = get_clean_config(arch)
    # cfg_cldice.prior_topo_cldice = True
    # VARIANTS[f"{arch}_only_cldice"] = cfg_cldice

    # cfg_bound = get_clean_config(arch)
    # cfg_bound.prior_shape_boundary = True
    # VARIANTS[f"{arch}_only_boundary"] = cfg_bound

    # cfg_adj = get_clean_config(arch)
    # cfg_adj.prior_spatial_adj = True
    # VARIANTS[f"{arch}_only_adjacency"] = cfg_adj

# ==========================================
# FAZA 3: INCREMENTAL LOSS ABLATION
# ==========================================
# for arch in GO_TO_ARCHS:
#     cfg_inc1 = get_clean_config(arch)
#     cfg_inc1.prior_hierarchical_bgs = True
#     cfg_inc1.prior_topo_cldice = True
#     VARIANTS[f"{arch}_inc_bgs_cldice"] = cfg_inc1

#     cfg_inc2 = copy.deepcopy(cfg_inc1)
#     cfg_inc2.prior_shape_boundary = True
#     VARIANTS[f"{arch}_inc_bgs_cldice_bound"] = cfg_inc2

#     cfg_inc3 = copy.deepcopy(cfg_inc2)
#     cfg_inc3.prior_spatial_adj = True
#     VARIANTS[f"{arch}_inc_all_losses"] = cfg_inc3

# ==========================================
# FAZA 4: INPUT/CONDITIONING ABLATION (W tym DSA i BG!)
# ==========================================
# for arch in GO_TO_ARCHS:
#     cfg_base = get_clean_config(arch)
    
#     # Sprawdzamy czy zmiana obrazu na sygnał DSA poprawia precyzję
#     # cfg_dsa = copy.deepcopy(cfg_base)
#     # cfg_dsa.in_use_dsa = True
#     # VARIANTS[f"{arch}_cond_dsa"] = cfg_dsa
    
#     # Sprawdzamy czy przekazanie "surowego" tła dodatkowo pomaga modelowi
#     cfg_bg = copy.deepcopy(cfg_base)
#     cfg_bg.in_use_bg = True
#     VARIANTS[f"{arch}_cond_bg"] = cfg_bg
    
#     cfg_vess = copy.deepcopy(cfg_base)
#     cfg_vess.in_use_vesselness = True
#     VARIANTS[f"{arch}_cond_vesselness"] = cfg_vess
    
#     cfg_side = copy.deepcopy(cfg_base)
#     cfg_side.in_use_side = True
#     VARIANTS[f"{arch}_cond_side"] = cfg_side
    
#     cfg_coords = copy.deepcopy(cfg_base)
#     cfg_coords.in_use_coords = True
#     VARIANTS[f"{arch}_cond_coords"] = cfg_coords

# # ==========================================
# # FAZA 5: FULL MODELS (Wszystkie priory aktywne)
# # ==========================================
# for arch in ARCHITECTURES:
#     cfg_full = get_clean_config(arch)
#     cfg_full.prior_hierarchical_bgs = True
#     cfg_full.prior_topo_cldice = True
#     cfg_full.prior_shape_boundary = True
#     cfg_full.prior_spatial_adj = True
#     cfg_full.in_use_dsa = True      
#     cfg_full.in_use_bg = True       
#     cfg_full.in_use_vesselness = True
#     cfg_full.in_use_side = True
#     cfg_full.in_use_coords = True
#     VARIANTS[f"full_{arch}"] = cfg_full

# print(f"Total ablation variants configured: {len(VARIANTS)}")

# ==========================================
# EXECUTION
# ==========================================
for variant, cfg in VARIANTS.items():
    variant_name = f"{variant}_cardiag"
    dm = CARDIAGDataModule("data/stratified/clean", use_physics_bg_mix=cfg.use_physics_bg_mix)
    
    model = train_with_clearml(
        f"semantic_seg_cardiag ({variant})",
        GeoCoroModule(cfg=cfg),
        dm,
        trainer_args()
    )
    test(model, dm, log_name="ablation", log_version=variant_name)