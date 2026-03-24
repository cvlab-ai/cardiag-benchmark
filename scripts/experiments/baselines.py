import json
from pathlib import Path
from typing import Any
import os

from pytorch_lightning import Trainer

from angio_3dmatch.data.lightning import ARCADEDataModule
from angio_3dmatch.model.classical_lightning import ClassicalSegmentationModule


DATA_PATH = "data/arcade_challenge_datasets"
OUTPUT_JSON_PATH = "outputs/eval/baseline_test_metrics.json"
WEIGHTS_DIR = "/home/shared/ucnet_weights/baselines"
UNET_CKPT_PATH = os.path.join(WEIGHTS_DIR, "unet.ckpt")
UNETPP_CKPT_PATH = os.path.join(WEIGHTS_DIR, "unetpp.ckpt")
NNUNET_CKPT_PATH = os.path.join(WEIGHTS_DIR, "nnunet.ckpt")
SWINUNETR_CKPT_PATH = os.path.join(WEIGHTS_DIR, "swinunetr.ckpt")
MEDNEXT_CKPT_PATH = os.path.join(WEIGHTS_DIR, "mednext.ckpt")
DEEPLAB_CE_DICE_CKPT_PATH = os.path.join(WEIGHTS_DIR, "deeplab_ce_dice.ckpt")
DEEPLAB_FOCAL_CKPT_PATH = os.path.join(WEIGHTS_DIR, "deeplab_focal.ckpt")
DEEPLAB_TVERSKY_CKPT_PATH = os.path.join(WEIGHTS_DIR, "deeplab_tversky.ckpt")


def run_one(
    architecture: str,
    ckpt_path: str,
    dm: ARCADEDataModule,
    accelerator: str,
    devices: int,
    strategy: str,
) -> dict[str, Any]:
    module = ClassicalSegmentationModule(architecture=architecture)

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        logger=True,
    )

    metrics = trainer.test(module, datamodule=dm, ckpt_path=ckpt_path)
    return metrics[0] if metrics else {}


def main(
    batch_size: int = 4,
    num_workers: int = 4,
    accelerator: str = "gpu",
    devices: int = 1,
    strategy: str = "auto",
) -> None:
    ckpts = {
        "unet": UNET_CKPT_PATH,
        "unetpp": UNETPP_CKPT_PATH,
        "nnunet": NNUNET_CKPT_PATH,
        "swinunetr": SWINUNETR_CKPT_PATH,
        "mednext": MEDNEXT_CKPT_PATH,
        "deeplab_ce_dice": DEEPLAB_CE_DICE_CKPT_PATH,
        "deeplab_focal": DEEPLAB_FOCAL_CKPT_PATH,
        "deeplab_tversky": DEEPLAB_TVERSKY_CKPT_PATH,
    }
    selected = {name: path for name, path in ckpts.items() if path}

    if not selected:
        raise ValueError("Set at least one checkpoint path in UNET_CKPT_PATH, UNETPP_CKPT_PATH, NNUNET_CKPT_PATH, or DEEPLAB_CKPT_PATH")

    dm = ARCADEDataModule(
        data_root=DATA_PATH,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    results: dict[str, dict[str, Any]] = {}
    for architecture, ckpt_path in selected.items():
        metrics = run_one(
            architecture=architecture,
            ckpt_path=ckpt_path,
            dm=dm,
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
        )
        results[architecture] = metrics
        print(f"[{architecture}] {json.dumps(metrics, indent=2, sort_keys=True)}")

    output_path = Path(OUTPUT_JSON_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved baseline test metrics to: {output_path}")


if __name__ == "__main__":
    main()
