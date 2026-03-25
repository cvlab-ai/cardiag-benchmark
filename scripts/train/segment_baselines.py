import argparse

from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.model.classical_lightning import ClassicalSegmentationModule
from angio_3dmatch.train import train_with_clearml, trainer_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "unetpp", "nnunet", "swin_unetr", "mednext", "deeplab"])
    parser.add_argument(
        "--loss",
        type=str,
        default="ce_dice",
        choices=[
            "ce_dice",
            "focal",
            "focal_dice",
            "tversky_a03_b07",
            "tversky_a07_b03",
            "ce_tversky_a03_b07",
            "ce_tversky_a07_b03",
        ],
    )
    args, _ = parser.parse_known_args()
    return args


args = parse_args()
selection = args.model
loss = args.loss
base_args = trainer_args()

model = ClassicalSegmentationModule(architecture=selection, loss_name=loss)

train_with_clearml(
    f"semantic_segmentation ({selection}) ({loss})",
    model,
    ARCADEDataModule("data/arcade_challenge_datasets"),
    base_args,
    tags=[selection, loss],
)
