import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import warnings

from tqdm import tqdm
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from monai.utils.enums import TraceKeys

from angio_3dmatch.model.modular_lightning import GeoCoroModule, GeoCoroConfig
from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from torchmetrics.functional.classification import multiclass_stat_scores

# Suppress the specific MONAI empty prediction warning to keep the console clean
warnings.filterwarnings(
    "ignore", 
    message="the prediction of class.*is all 0", 
    category=UserWarning
)

def compute_95_ci(data, n_bootstraps=1000):
    data = np.array(data)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return np.nan, np.nan
    
    bootstrapped_means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_bootstraps)]
    mean_val = np.mean(data)
    ci_margin = 1.96 * np.std(bootstrapped_means)
    return mean_val, ci_margin

def compute_diameter_error(pred_mask, gt_mask):
    pred_b, gt_b = pred_mask > 0.5, gt_mask > 0.5
    if not np.any(gt_b): return np.nan
    
    skeleton = skeletonize(gt_b)
    if not np.any(skeleton): return np.nan

    gt_radius_map = distance_transform_edt(gt_b)
    pred_radius_map = distance_transform_edt(pred_b)

    gt_diameters = 2 * gt_radius_map[skeleton]
    pred_diameters = 2 * pred_radius_map[skeleton]

    return np.mean(np.abs(gt_diameters - pred_diameters))

def evaluate_checkpoints(checkpoints, dm, model_class, num_classes=27, device="cuda"):
    dm.setup(stage="test")
    dl_test = dm.test_dataloader()
    
    dice_metric = DiceMetric(include_background=False, reduction="none")
    hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="none")

    all_aggregate_results = []

    for task_name, ckpt_path in checkpoints:
        print(f"\n--- Evaluating: {task_name} | {ckpt_path} ---")
        model = model_class.load_from_checkpoint(ckpt_path).to(device)
        model.eval()

        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)

        sample_results = []

        with torch.no_grad():
            for batch in tqdm(dl_test, desc="Testing Samples"):
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                dir_paths = batch["dir_path"] 

                base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
                x, y = base_model._prepare_input(batch)

                logits = model(x)
                if isinstance(logits, tuple): logits = logits[0]
                
                preds = F.softmax(logits, dim=1)
                pred_indices = torch.argmax(preds, dim=1)
                y_indices = torch.argmax(y, dim=1)
                
                preds_onehot = F.one_hot(pred_indices, num_classes=num_classes).permute(0, 3, 1, 2).float()
                
                dice_batch = dice_metric(y_pred=preds_onehot, y=y) 
                hd95_batch = hd95_metric(y_pred=preds_onehot, y=y) 
                
                for i in range(x.size(0)):
                    sample_id = Path(dir_paths[i]).name
                    
                    sample_dice = dice_batch[i].cpu().numpy()
                    sample_hd95 = hd95_batch[i].cpu().numpy()
                    
                    fg_mean_dice = np.nanmean(sample_dice) 
                    fg_mean_hd95 = np.nanmean(sample_hd95)

                    # --- F1 Score (Zero-Division Fix) ---
                    stats = multiclass_stat_scores(
                        pred_indices[i:i+1], 
                        y_indices[i:i+1], 
                        num_classes=num_classes, 
                        average=None
                    )
                    
                    tp = stats[:, 0].float()
                    fp = stats[:, 1].float()
                    fn = stats[:, 3].float()
                    
                    denominator = (2 * tp) + fp + fn
                    
                    # If TP, FP, and FN are all 0, the class is absent. Set to NaN
                    sample_f1_all_classes = torch.where(
                        denominator > 0, 
                        (2 * tp) / denominator, 
                        torch.tensor(float('nan'), device=device)
                    ).cpu().numpy()
                    
                    sample_f1_fg = sample_f1_all_classes[1:]
                    fg_mean_f1 = np.nanmean(sample_f1_fg)
                    # ------------------------------------

                    sample_pred_np = preds_onehot[i].cpu().numpy() 
                    sample_gt_np = y[i].cpu().numpy()              
                    
                    fg_pred_mask = np.sum(sample_pred_np[1:], axis=0) > 0
                    fg_gt_mask = np.sum(sample_gt_np[1:], axis=0) > 0
                    
                    dia_error = compute_diameter_error(fg_pred_mask, fg_gt_mask)

                    row = {
                        "task": task_name,
                        "sample_id": sample_id,
                        "dir_path": dir_paths[i],
                        "fg_mean_f1": fg_mean_f1,
                        "fg_mean_dice": fg_mean_dice,
                        "fg_mean_hd95": fg_mean_hd95,
                        "diameter_error": dia_error
                    }
                    
                    # Save per-class metrics
                    for cls_idx in range(1, num_classes):
                        row[f"class_{cls_idx}_f1"] = sample_f1_all_classes[cls_idx]
                        row[f"class_{cls_idx}_dice"] = sample_dice[cls_idx - 1]
                        row[f"class_{cls_idx}_hd95"] = sample_hd95[cls_idx - 1] 

                    sample_results.append(row)
        
        dice_metric.reset()
        hd95_metric.reset()

        df_task = pd.DataFrame(sample_results)
        task_csv_name = f"results_{task_name.replace('+', '').replace('/', '_')}.csv"
        df_task.to_csv(task_csv_name, index=False)
        print(f"Saved sample metrics to {task_csv_name}")

        agg_row = {"task": task_name}
        for metric in ["fg_mean_f1", "fg_mean_dice", "fg_mean_hd95", "diameter_error"]:
            mean_val, ci_val = compute_95_ci(df_task[metric].dropna())
            agg_row[f"{metric}_mean"] = mean_val
            agg_row[f"{metric}_ci95"] = ci_val
            
        all_aggregate_results.append(agg_row)

    df_agg = pd.DataFrame(all_aggregate_results)
    df_agg.to_csv("master_aggregate_results.csv", index=False)
    print("\nSaved master aggregate metrics to master_aggregate_results.csv")
    print(df_agg[["task", "fg_mean_f1_mean", "fg_mean_dice_mean", "fg_mean_hd95_mean"]].to_string(index=False))

if __name__ == "__main__":
    torch.serialization.add_safe_globals([TraceKeys, GeoCoroConfig])

    CHECKPOINTS = [
        ("+respiratory", "best.ckpt")
    ]
    dm = CARDIAGDataModule("data/stratified/clean", batch_size=32)
    evaluate_checkpoints(CHECKPOINTS, dm, model_class=GeoCoroModule)
