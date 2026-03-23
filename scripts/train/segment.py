from angio_3dmatch.model.lightning import GeoCoroModule
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args


# PRETRAINED_PATH="checkpoints/pretraining-epoch-epoch=99.ckpt"
# model = UNetModule.load_from_checkpoint(PRETRAINED_PATH)

model = GeoCoroModule()

train_with_clearml(
    "semantic_segmentation",
    model,
    ARCADEDataModule("data/arcade_challenge_datasets"),
    trainer_args()
)