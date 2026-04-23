import torch

from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger


def _register_safe_globals_for_torch_load():
    try:
        from monai.utils.enums import TraceKeys
        from angio_3dmatch.model.modular_lightning import GeoCoroConfig
        torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])
    except Exception:
        pass


def test(model, dm, log_name, log_version, best_path=None):
    torch.set_float32_matmul_precision('medium')
    model.eval()
    _register_safe_globals_for_torch_load()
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
    trainer.test(model, datamodule=dm, ckpt_path=best_path)
  