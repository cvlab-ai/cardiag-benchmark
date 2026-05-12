import argparse
from angio_3dmatch.data.cardiag.lightning import CARDIAGCenterKFoldDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.model.modular_lightning import GeoCoroConfig, GeoCoroModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


DEFAULT_MODELS = ["convnextv2_deeplab", "vmunet", "segformer_big", "fpn"]
DATA_ROOT = "data/stratified/clean"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--max_epochs", type=int, required=True)
    args = parser.parse_args()

    fold_builder = CARDIAGCenterKFoldDataModule(
        data_root=DATA_ROOT, cfg=AugmentationConfig(), seed=SEED, fold_index=args.fold
    )
    fold_builder.setup()
    
    center_id = fold_builder.fold_splits[args.fold]["center_id"]
    run_name = f"{args.model}_center{center_id}_fold{args.fold}"
    print(f"\n=== Training {run_name} ===")

    dm = CARDIAGCenterKFoldDataModule(
        data_root=DATA_ROOT, cfg=AugmentationConfig(), seed=SEED, fold_index=args.fold
    )

    model, best_model_path = train_with_clearml(
        f"semantic_seg_cardiag (center_kfold_{args.model}_center{center_id})",
        GeoCoroModule(cfg=get_clean_config(args.model)),
        dm,
        args,
        False,
        return_best_model_path=True,
    )
    test(model, dm, log_name="center_kfold", log_version=run_name, best_path=best_model_path)

if __name__ == "__main__":
    main()