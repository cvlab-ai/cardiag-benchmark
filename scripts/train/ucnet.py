from angio_3dmatch.model.ucnet import UCNetModule
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args

train_with_clearml(
    "semantic_segmentation",
    UCNetModule(),
    ARCADEDataModule(),
    trainer_args()
)
