import torch
import sys
from pathlib import Path
import pandas as pd
from monai.utils.enums import TraceKeys

from angio_3dmatch.data.cardiag.lightning import CARDIAGCenterKFoldDataModule
from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.test import evaluate_checkpoints

DATA_ROOT = "data/stratified/clean"
MODELS = ["convnextv2_deeplab", "vmunet", "segformer_big", "fpn"]
TEMP_SUFFIX = "_center_cross_validation_tmp"
FINAL_AGG_PATH = Path("master_aggregate_results_center_cross_validation.csv")

def main():
    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    # discover available center folds
    fold_builder = CARDIAGCenterKFoldDataModule(data_root=DATA_ROOT)
    fold_builder.setup()

    if len(fold_builder.fold_splits) == 0:
        print("No center folds found")
        sys.exit(1)

    aggregate_frames = []

    for model in MODELS:
        for fold_idx, split in enumerate(fold_builder.fold_splits):
            center_id = split.get("center_id")
            run_name = f"{model}_center{center_id}_fold{fold_idx}"
            ckpt_path = f"checkpoints/semantic_seg_cardiag (center_kfold_{model}_center{center_id})-best.ckpt"

            dm = CARDIAGCenterKFoldDataModule(data_root=DATA_ROOT, fold_index=fold_idx, batch_size=32)

            try:
                evaluate_checkpoints(
                    [(run_name, ckpt_path)],
                    dm,
                    model_class=GeoCoroModule,
                    mc_passes=5,
                    suffix=TEMP_SUFFIX,
                )
                temp_path = Path(f"master_aggregate_results{TEMP_SUFFIX}.csv")
                if temp_path.exists():
                    aggregate_frames.append(pd.read_csv(temp_path))
            except Exception:
                print(f"Evaluation failed for fold {fold_idx} (center {center_id})")

    if aggregate_frames:
        df_all = pd.concat(aggregate_frames, ignore_index=True)
        df_all.to_csv(FINAL_AGG_PATH, index=False)
        print(f"Saved master aggregate metrics to {FINAL_AGG_PATH}")
    else:
        print("No aggregate results collected")


if __name__ == "__main__":
    main()
