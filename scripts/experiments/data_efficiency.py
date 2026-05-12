import argparse

from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.train import train_with_clearml
from angio_3dmatch.test import test


DATA_FRACS = [x / 10.0 for x in range(1, 11)]
DATA_ROOT = "data/stratified/clean"
DEFAULT_MAX_STEPS = 8000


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


def run(model_name: str, suffix: str, max_steps: int, frac: float):
    """Run a single data-efficiency experiment for one model and one data fraction."""
    variant = suffix or f"baseline_{model_name}"
    model_cfg = get_clean_config(model_name)
    augmentation_cfg = AugmentationConfig()
    train_args = argparse.Namespace(max_steps=max_steps)

    dm = CARDIAGDataModule(
        DATA_ROOT,
        cfg=augmentation_cfg,
        subset_fraction=frac,
        seed=42,
    )
    model, best_model_path = train_with_clearml(
        f"semantic_segmentation (data_efficiency: {frac} ({variant}))",
        GeoCoroModule(cfg=model_cfg),
        dm,
        train_args,
        False,
        return_best_model_path=True,
    )
    test(
        model,
        dm,
        log_name="data_efficiency",
        log_version=f"{frac} ({variant})",
        best_path=best_model_path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--suffix", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--frac", type=float, required=True, help="Subset fraction to run (e.g. 0.1)")
    args = parser.parse_args()

    run(args.model, args.suffix, args.max_steps, args.frac)


if __name__ == "__main__":
    main()
