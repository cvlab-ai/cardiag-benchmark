import torch

from pathlib import Path
from monai.utils.enums import TraceKeys
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.test import evaluate_checkpoints


if __name__ == "__main__":
    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    ckpt_dir = Path("checkpoints")
    
    CHECKPOINTS = []
    if ckpt_dir.exists():
        for ckpt_path in ckpt_dir.rglob("*.ckpt"):
            task_name = ckpt_path.parent.name if ckpt_path.parent.name != "checkpoints" else ckpt_path.stem
            if task_name == "semantic_seg_cardiag (baseline_segresnet)-best": continue
            
            CHECKPOINTS.append((task_name, str(ckpt_path)))
    else:
        CHECKPOINTS = []


    print(f"Found {len(CHECKPOINTS)} checkpoints to evaluate:")
    for task, path in CHECKPOINTS:
        print(f" - Task: {task} | Path: {path}")

    if CHECKPOINTS:
        dm = CARDIAGDataModule("data/stratified/clean", batch_size=32)
        evaluate_checkpoints(CHECKPOINTS, dm, model_class=GeoCoroModule, mc_passes=5)
    else:
        print("No checkpoints found. Evaluation aborted.")
