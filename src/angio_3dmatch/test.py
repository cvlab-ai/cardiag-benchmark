import torch

from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger


def test(model, dm, log_name, log_version):
    torch.set_float32_matmul_precision('medium')
    model.eval()
    logger = CSVLogger(
        save_dir="logs", 
        name=log_name, 
        version=log_version
    )
    trainer = Trainer(
        accelerator="gpu",
        devices=-1,
        strategy="ddp_find_unused_parameters_true",
        enable_progress_bar=True,
        logger=logger
    )
    trainer.test(model, datamodule=dm)
  