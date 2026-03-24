import json
from pathlib import Path

import torch
from pytorch_lightning import Trainer

from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.model.lightning import GeoCoroModule


CHECKPOINT_PATH = "path/to/geocoro_checkpoint.ckpt"
DATA_PATH = "data/arcade_challenge_datasets"
BATCH_SIZE = 4
NUM_WORKERS = 4
OUTPUT_JSON = "outputs/eval/geocoro_lightning_test.json"


def main() -> None:
    torch.set_float32_matmul_precision("medium")

    dm = ARCADEDataModule(
        data_root=DATA_PATH,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    module = GeoCoroModule.load_from_checkpoint(CHECKPOINT_PATH, map_location="cpu")
    module.eval()

    trainer = Trainer(
        accelerator="auto",
        devices=-1,
        strategy="auto",
        precision="32",
        logger=True,
        enable_progress_bar=True,
    )

    metrics = trainer.test(module, datamodule=dm)

    output_path = Path(OUTPUT_JSON)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Saved test metrics to: {output_path}")


if __name__ == "__main__":
    main()
