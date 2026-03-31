from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


# VARIANTS = {
#     "dl_baseline": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=False, 
#         use_cldice=False, use_side=False, model="deeplab"
#     ),
#     "dl_vesselness": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=True, 
#         use_cldice=False, model="deeplab"
#     ),
#     "dl_side": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=False, 
#         use_cldice=False, use_side=True, model="deeplab"
#     ),
#     "dl_cond": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=True, 
#         use_cldice=False, use_side=True, model="deeplab"
#     ),
#     "dl_cldice": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=False, 
#         use_cldice=True, use_side=False, model="deeplab"
#     ),
#     "dl_bgs": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=True, use_vesselness=False, 
#         use_cldice=False, use_side=False, model="deeplab"
#     ),
#     "dl_ctrs": GeoCoroConfig(
#         use_ctrs_loss=True, use_bgs=False, use_vesselness=False, 
#         use_cldice=False, use_side=False, model="deeplab"
#     ),
#     "dl_cond_cldice_bgs": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=True, use_vesselness=True, 
#         use_cldice=True, use_side=True, model="deeplab"
#     ),
#     "dl_full": GeoCoroConfig(
#         use_ctrs_loss=True, use_bgs=True, use_vesselness=True, 
#         use_cldice=True, use_side=True, model="deeplab"
#     ),
#     "unet_cond": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=False, use_vesselness=True, 
#         use_cldice=False, use_side=True, model="unet"
#     ),
#     "unet_cond_cldice_bgs": GeoCoroConfig(
#         use_ctrs_loss=False, use_bgs=True, use_vesselness=True, 
#         use_cldice=True, use_side=True, model="unet"
#     )
# }


VARIANTS = {
    "dl0": GeoCoroConfig(
        use_ctrs_loss=False,
        use_bgs=False,
        use_vesselness=False,
        use_cldice=False,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
    ),
    "dl1": GeoCoroConfig(
        use_ctrs_loss=False,
        use_bgs=False,
        use_vesselness=False,
        use_cldice=True,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
    ),
    "dl2": GeoCoroConfig(
        use_ctrs_loss=False,
        use_bgs=True,
        use_vesselness=False,
        use_cldice=False,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
    ),
    "dl3": GeoCoroConfig(
        use_ctrs_loss=True,
        use_bgs=False,
        use_vesselness=False,
        use_cldice=False,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
    ),
    "dl4": GeoCoroConfig(
        use_ctrs_loss=False,
        use_bgs=False,
        use_vesselness=True,
        use_cldice=False,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
    ),
}


# for variant, cfg in VARIANTS.items():
#     dm = ARCADEDataModule("data/arcade_challenge_datasets")
#     model = train_with_clearml(
#         f"semantic_segmentation (ablation: {variant})",
#         GeoCoroModule(cfg=cfg),
#         dm,
#         trainer_args()
#     )
#     test(model, dm, log_name="ablation", log_version=variant)



for variant, cfg in VARIANTS.items():
    variant = f"{variant}_cardiag"
    dm = CARDIAGDataModule("data/cardiag")
    model = train_with_clearml(
        f"semantic_segmentation (ablation: {variant})",
        GeoCoroModule(cfg=cfg),
        dm,
        trainer_args()
    )
    test(model, dm, log_name="ablation", log_version=variant)
