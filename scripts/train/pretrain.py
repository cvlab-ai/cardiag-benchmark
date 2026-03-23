from angio_3dmatch.model.lightning import GeoCoroModule
from angio_3dmatch.data.lightning import RRTDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args

train_with_clearml(
    "pretraining",
    GeoCoroModule(),
    RRTDataModule(),
    trainer_args()
)
