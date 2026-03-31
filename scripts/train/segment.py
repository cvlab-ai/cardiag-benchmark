from angio_3dmatch.model.lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.train import train_with_clearml, trainer_args

model = GeoCoroModule(
    cfg=GeoCoroConfig(
        use_ctrs_loss=False,
        use_bgs=False,
        use_vesselness=False,
        use_cldice=False,
        use_side=True,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup = False,
        use_binary_prior=False
    )
)

train_with_clearml(
    "semantic_segmentation",
    model,
    ARCADEDataModule("data/arcade_challenge_datasets", subset_fraction=0.25),
    trainer_args()
)

# train_with_clearml(
#     "semantic_segmentation",
#     model,
#     CARDIAGDataModule("data/cardiag", batch_size=8),
#     trainer_args()
# )