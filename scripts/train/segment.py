from angio_3dmatch.model.lightning import UNetModule
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args

train_with_clearml(
    "semantic_segmentation",
    UNetModule(),
    ARCADEDataModule("data/arcade_challenge_datasets"),
    trainer_args()
)
