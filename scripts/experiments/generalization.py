from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


def run(suffix, ckpt, cfg, finetune=False):
    dm = ARCADEDataModule("data/arcade_challenge_datasets", subset_fraction=frac)
    model = GeoCoroModule.load_from_checkpoint(ckpt, cfg=cfg)
    
    if finetune:
        model = train_with_clearml(
            f"semantic_segmentation (generalization (finetune {suffix}))",
            model,
            dm,
            trainer_args()
        )
    test(model, dm, log_name="generalization", log_version=f"({'finetuned' if finetune else ''} {suffix})")

# TODO: add paths
run("baseline", "", GeoCoroConfig(use_ctrs_loss=False, use_bgs=False, use_cldice=False))
run("proposed", "", GeoCoroConfig())
run("baseline", "", GeoCoroConfig(use_ctrs_loss=False, use_bgs=False, use_cldice=False), finetune=True)
run("proposed", "", GeoCoroConfig(), finetune=True)
