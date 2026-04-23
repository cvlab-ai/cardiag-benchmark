# from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
# from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


DATA_FRACS = [x / 10.0 for x in range(1, 11)]
DATA_ROOT = "data/stratified/clean"


def get_clean_config(model_name: str = "unet") -> GeoCoroConfig:
    return GeoCoroConfig(
        model_name=model_name,
        in_use_dsa=False,
        in_use_bg=False,
        in_use_vesselness=False,
        in_use_side=False,
        in_use_coords=False,
        prior_hierarchical_bgs=False,
        prior_topo_cldice=False,
        prior_shape_boundary=False,
        prior_spatial_adj=False,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup=False,
    )

def run(suffix, cfg):
    for frac in DATA_FRACS:
        # dm = ARCADEDataModule("data/arcade_challenge_datasets", subset_fraction=frac)
        dm = CARDIAGDataModule(
            DATA_ROOT,
            cfg=AugmentationConfig(),
            subset_fraction=frac,
            seed=42,
        )
        model, best_model_path = train_with_clearml(
            f"semantic_segmentation (data_efficiency: {frac} ({suffix}))",
            GeoCoroModule(cfg=cfg),
            dm,
            trainer_args(),
            return_best_model_path=True
        )
        test(model, dm, log_name="data_efficiency", log_version=f"{frac} ({suffix})", best_path=best_model_path)

# run("baseline", GeoCoroConfig(use_ctrs_loss=False, use_bgs=False, use_cldice=False))
# run("proposed", GeoCoroConfig())
run("baseline", get_clean_config("unet"))
