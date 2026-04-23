import argparse
import torch
import sys
from pathlib import Path
from monai.utils.enums import TraceKeys
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from angio_3dmatch.test import evaluate_checkpoints

def main():
    parser = argparse.ArgumentParser(description="Evaluate a single architecture checkpoint.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the .ckpt file")
    parser.add_argument("--task_name", type=str, required=True, help="Name of the task/architecture")
    args = parser.parse_args()

    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    dm = CARDIAGDataModule("data/stratified/clean", batch_size=8) 
    checkpoint_to_evaluate = [(args.task_name, args.ckpt_path)]
    try:
        evaluate_checkpoints(checkpoint_to_evaluate, dm, model_class=GeoCoroModule, mc_passes=5)
    except Exception as e:
        sys.exit(1)

if __name__ == "__main__":
    main()
