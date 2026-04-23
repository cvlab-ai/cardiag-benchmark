import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from angio_3dmatch.data.cardiag.lightning import CARDIAGKFoldDataModule
from angio_3dmatch.data.cardiag.transforms import AugmentationConfig
from angio_3dmatch.model.modular_lightning import GeoCoroConfig, GeoCoroModule


# TODO: choose models
DEFAULT_MODELS = ["unet", "attention_unet"]
MONITOR_METRIC = "val/f1_fg_mean"


def get_clean_config(model_name: str) -> GeoCoroConfig:
    return GeoCoroConfig(
        model_name=model_name,
        in_use_dsa=False,
        in_use_bg=False,
        in_use_vesselness=False,
        in_use_side=False,
        in_use_coords=False,
        prior_hierarchical_bgs=False,
        prior_topo_cldice=False,
        prior_shape_boundary=False,
        prior_spatial_adj=False,
        use_ema=True,
        use_small_loss_trick=False,
        use_mixup=False,
    )


def _to_float(value: Any) -> float:
    try:
        if value is None or value == "":
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_best_val_row(metrics_csv: Path, monitor_key: str) -> dict[str, float]:
    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"No rows in metrics file: {metrics_csv}")

    best_row: dict[str, str] | None = None
    best_score = -np.inf

    for row in rows:
        score = _to_float(row.get(monitor_key))
        if np.isnan(score):
            continue
        if score > best_score:
            best_score = score
            best_row = row

    if best_row is None:
        raise RuntimeError(f"Metric '{monitor_key}' not found in {metrics_csv}")

    numeric_row: dict[str, float] = {}
    for k, v in best_row.items():
        fv = _to_float(v)
        if not np.isnan(fv):
            numeric_row[k] = fv
    return numeric_row


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="CARDIAG k-fold multi-model training")
    parser.add_argument("--data-root", type=str, default="data/stratified/clean")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/cardiag_kfold_models")
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=-1)
    parser.add_argument("--strategy", type=str, default="ddp_find_unused_parameters_true")
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)

    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    per_fold_csv = output_dir / "best_val_per_fold.csv"
    summary_csv = output_dir / "crossval_summary.csv"

    per_fold_rows: list[dict[str, Any]] = []

    # This pass creates/loads the exact fold split file used later by every model.
    fold_builder = CARDIAGKFoldDataModule(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cfg=AugmentationConfig(),
        k_folds=args.k_folds,
        seed=args.seed,
        fold_index=0,
    )
    fold_builder.setup()
    effective_folds = len(fold_builder.fold_splits)
    if effective_folds == 0:
        raise RuntimeError("No folds available. Check data_root and dataset structure.")

    print(f"Using {effective_folds} folds shared across models")
    print(f"Models: {args.models}")
    print(f"Trainer strategy: {args.strategy}")

    for model_name in args.models:
        for fold_idx in range(effective_folds):
            run_name = f"{model_name}_fold{fold_idx}"
            print(f"\n=== Training {run_name} ===")

            pl.seed_everything(args.seed, workers=True)

            dm = CARDIAGKFoldDataModule(
                data_root=args.data_root,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                cfg=AugmentationConfig(),
                k_folds=args.k_folds,
                seed=args.seed,
                fold_index=fold_idx,
            )

            model = GeoCoroModule(cfg=get_clean_config(model_name))
            logger = CSVLogger(save_dir=str(logs_dir), name=model_name, version=f"fold_{fold_idx}")
            checkpoint = ModelCheckpoint(
                dirpath=str(output_dir / "checkpoints" / model_name),
                filename=f"fold_{fold_idx}-best",
                monitor=MONITOR_METRIC,
                mode="max",
                save_top_k=1,
                enable_version_counter=False,
            )

            trainer = Trainer(
                max_epochs=args.max_epochs,
                callbacks=[checkpoint],
                logger=logger,
                accelerator=args.accelerator,
                devices=args.devices,
                strategy=args.strategy,
                deterministic=False,
                enable_progress_bar=True,
            )

            trainer.fit(model, datamodule=dm)

            metrics_csv = Path(logger.log_dir) / "metrics.csv"
            best_row = load_best_val_row(metrics_csv, MONITOR_METRIC)

            row: dict[str, Any] = {
                "model": model_name,
                "fold": fold_idx,
                "best_checkpoint": checkpoint.best_model_path,
                "best_score": _to_float(checkpoint.best_model_score.item() if checkpoint.best_model_score is not None else float("nan")),
            }
            for k, v in best_row.items():
                if k.startswith("val/") or k in {"epoch", "step"}:
                    row[k] = v

            per_fold_rows.append(row)

    all_keys = set()
    for row in per_fold_rows:
        all_keys.update(row.keys())

    preferred_front = ["model", "fold", "best_score", "best_checkpoint", "epoch", "step"]
    remaining = sorted([k for k in all_keys if k not in preferred_front])
    fieldnames = [k for k in preferred_front if k in all_keys] + remaining
    write_csv(per_fold_csv, per_fold_rows, fieldnames)

    summary_rows: list[dict[str, Any]] = []
    models = sorted(set(row["model"] for row in per_fold_rows))
    metric_cols = sorted(
        {
            k
            for row in per_fold_rows
            for k, v in row.items()
            if isinstance(v, (float, int)) and k not in {"fold"}
        }
    )

    for model_name in models:
        model_rows = [r for r in per_fold_rows if r["model"] == model_name]
        out: dict[str, Any] = {"model": model_name, "n_folds": len(model_rows)}
        for col in metric_cols:
            vals = np.array([_to_float(r.get(col)) for r in model_rows], dtype=np.float64)
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                continue
            out[f"mean_{col}"] = float(np.mean(vals))
            out[f"std_{col}"] = float(np.std(vals, ddof=0))
        summary_rows.append(out)

    summary_keys = set()
    for row in summary_rows:
        summary_keys.update(row.keys())
    summary_fieldnames = ["model", "n_folds"] + sorted([k for k in summary_keys if k not in {"model", "n_folds"}])
    write_csv(summary_csv, summary_rows, summary_fieldnames)

    print(f"\nSaved: {per_fold_csv}")
    print(f"Saved: {summary_csv}")


if __name__ == "__main__":
    main()
