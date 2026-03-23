from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test


DATA_FRACS = [x / 10.0 for x in range(1, 11)]

def run(suffix, cfg):
    for frac in DATA_FRACS:
        dm = ARCADEDataModule("data/arcade_challenge_datasets", subset_fraction=frac)
        model = train_with_clearml(
            f"semantic_segmentation (data_efficiency: {frac} ({suffix}))",
            GeoCoroModule(cfg=cfg),
            dm,
            trainer_args()
        )
        test(model, dm, log_name="data_efficiency", log_version=f"{frac} ({suffix})")

run("baseline", GeoCoroConfig(use_ctrs_loss=False, use_bgs=False, use_cldice=False))
run("proposed", GeoCoroConfig())
