import torch

from pathlib import Path
from monai.utils.enums import TraceKeys

from scripts.experiments.compute_metrics import evaluate_checkpoints
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig


def eval_ckpts_ensemble_mode(ensemble_mode, checkpoints):
    dm = CARDIAGDataModule("data/stratified/clean", batch_size=32)
    ckpt_copy = [
        (f"x {ensemble_mode}", y) for x, y in checkpoints
    ]
    evaluate_checkpoints(ckpt_copy, dm, model_class=GeoCoroModule, mc_passes=5,
                         ensemble_voting_mode=ensemble_mode)

if __name__ == "__main__":
    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    ckpt_dir = Path("checkpoints")


    CHECKPOINTS = [
        ("sth+sth+sth", (

        ))
    ]

    ENSEMBLE_MODES = [
        "soft_voting",
        "entropy_weighted",
        "hard_voting"
    ]

    for task, path in CHECKPOINTS:
        print(f" - Task: {task} | Path: {path}")

    for mode in ENSEMBLE_MODES:
        eval_ckpts_ensemble_mode(mode, CHECKPOINTS)