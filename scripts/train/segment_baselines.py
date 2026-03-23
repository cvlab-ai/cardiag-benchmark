import argparse

from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.model.classical_lightning import ClassicalSegmentationModule
from angio_3dmatch.train import train_with_clearml, trainer_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "unetpp", "nnunet", "swin_unetr", "mednext"])
    args, _ = parser.parse_known_args()
    return args


selection = parse_args().model
base_args = trainer_args()

model = ClassicalSegmentationModule(architecture=selection)

train_with_clearml(
    f"semantic_segmentation",
    model,
    ARCADEDataModule("data/arcade_challenge_datasets"),
    base_args,
    tags=[selection],
)
