from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.model.classical_lightning import ClassicalSegmentationModule
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args
from angio_3dmatch.test import test

import torch
torch.serialization.add_safe_globals([GeoCoroConfig])

def run(suffix, model, finetune=False):
    # dm = CARDIAGDataModule("data/cardiag")
    dm = ARCADEDataModule("data/arcade_challenge_datasets")
    if finetune:
        model = train_with_clearml(
            f"semantic_segmentation (generalization (finetune {suffix}))",
            model,
            dm,
            trainer_args()
        )
    test(model, dm, log_name="generalization", log_version=f"({'finetuned' if finetune else ''} {suffix})")

# run("baseline", ClassicalSegmentationModule.load_from_checkpoint("/home/dominik/ucnet/checkpoints/semantic_segmentation (deeplab) (ce_dice)-epoch-epoch=39-v1.ckpt"))

a = "/home/dominik/ucnet/checkpoints/semantic_segmentation (ablation: dl_full_proposed)-epoch-epoch=99.ckpt"
b = "/home/dominik/ucnet/checkpoints/semantic_segmentation-epoch-epoch=139.ckpt"
c = "/home/dominik/ucnet/checkpoints/semantic_segmentation-epoch-epoch=99-v7.ckpt"
run("proposed", GeoCoroModule.load_from_checkpoint(b, strict=False))
