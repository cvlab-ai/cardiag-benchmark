import torch
import sys
from pathlib import Path
from monai.utils.enums import TraceKeys

from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.test import evaluate_checkpoints

DATA_ROOT = "data/stratified/clean"

MODELS = ["convnextv2_deeplab", "vmunet", "segformer_big", "fpn"]
FRACS = [0.1, 0.2, 0.4, 0.5, 0.8]

def main():
    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    ckpt_list = []
    for model in MODELS:
        for frac in FRACS:
            run_name = f"{model}_frac_{frac}"
            ckpt_path = Path(f"checkpoints/semantic_segmentation (data_efficiency: {frac} ({model}))-best.ckpt")
            ckpt_list.append((run_name, str(ckpt_path)))

    dm = CARDIAGDataModule(DATA_ROOT, batch_size=8)

    try:
        evaluate_checkpoints(ckpt_list, dm, model_class=GeoCoroModule, mc_passes=5, suffix="data_efficiency")
    except Exception:
        sys.exit(1)


if __name__ == "__main__":
    main()
