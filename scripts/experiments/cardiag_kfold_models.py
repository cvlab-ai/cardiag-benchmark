import argparse

from angio_3dmatch.data.cardiag.lightning import CARDIAGKFoldDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.model.modular_lightning import GeoCoroConfig, GeoCoroModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


# TODO: choose models
DEFAULT_MODELS = ["convnextv2_deeplab", "vmunet", "segnext_big", "fpn"]
DATA_ROOT = "data/stratified/clean"
K_FOLDS = 5
SEED = 42

def get_clean_config(model_name: str) -> GeoCoroConfig:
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

def main() -> None:
    fold_builder = CARDIAGKFoldDataModule(
        data_root=DATA_ROOT,
        cfg=AugmentationConfig(),
        k_folds=K_FOLDS,
        seed=SEED,
        fold_index=0,
    )
    fold_builder.setup()
    effective_folds = len(fold_builder.fold_splits)
    if effective_folds == 0:
        raise RuntimeError("No folds available. Check data_root and dataset structure.")

    print(f"Using {effective_folds} folds shared across models")
    print(f"Models: {DEFAULT_MODELS}")

    for model_name in DEFAULT_MODELS:
        for fold_idx in range(effective_folds):
            run_name = f"{model_name}_fold{fold_idx}"
            print(f"\n=== Training {run_name} ===")

            dm = CARDIAGKFoldDataModule(
                data_root=DATA_ROOT,
                cfg=AugmentationConfig(),
                k_folds=K_FOLDS,
                seed=SEED,
                fold_index=fold_idx,
            )

            model, best_model_path = train_with_clearml(
                f"semantic_seg_cardiag (kfold_{model_name}_fold{fold_idx})",
                GeoCoroModule(cfg=get_clean_config(model_name)),
                dm,
                trainer_args(),
                False,
                return_best_model_path=True
            )
            test(model, dm, log_name="kfold", log_version=run_name, best_path=best_model_path)


if __name__ == "__main__":
    main()
