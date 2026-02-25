import torch
import numpy as np
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from cleanlab.segmentation.filter import find_label_issues
from cleanlab.segmentation.rank import get_label_quality_scores
from angio_3dmatch.model.lightning import UNetModule
from angio_3dmatch.data.lightning import ARCADEDataModule
from monai.losses import DiceLoss
from torchmetrics.classification import MultilabelF1Score
import matplotlib
matplotlib.use('WebAgg')
matplotlib.rcParams['webagg.port'] = 2137
matplotlib.rcParams['webagg.address'] = '0.0.0.0'
matplotlib.rcParams['webagg.open_in_browser'] = False
import matplotlib.pyplot as plt


CHECKPOINT_PATH = "/home/dominik/ucnet/checkpoints/semantic_segmentation-epoch-epoch=39-v20.ckpt"
DATA_DIR = "data/arcade_challenge_datasets"
BATCH_SIZE = 8
DOWNSAMPLE = 4
OUTPUT_FILE = "report.json"


def fast_audit(model, loader):
    results = []
    model.eval()
    num_classes = 20

    with torch.no_grad():
        for batch in tqdm(loader):
            x = batch["conditioned_input"].cuda()
            y = batch["label"].cuda() 
            image_ids = batch["image_id"]
            
            logits = model.generator(x)
            probs = torch.sigmoid(logits) 
            
            pred_maps = torch.argmax(probs, dim=1) + 1
            masks = (probs.max(dim=1)[0] > 0.5)
            final_preds = (pred_maps * masks).long()

            if y.ndim == 4:
                gt_maps = torch.argmax(y, dim=1) + 1
                gt_masks = (y.max(dim=1)[0] > 0.5)
                final_targets = (gt_maps * gt_masks).long()
            else:
                final_targets = y.long()

            for i in range(x.shape[0]):
                f1_val = calculate_weighted_f1(final_preds[i], final_targets[i], num_classes)
                
                results.append({
                    "image_id": image_ids[i].item() if torch.is_tensor(image_ids[i]) else image_ids[i], 
                    "weighted_f1": float(f1_val),
                    "vessel_pixels": int(final_targets[i].gt(0).sum().item())
                })

    df = pd.DataFrame(results).sort_values("weighted_f1", ascending=True)
    
    mean_f1 = df["weighted_f1"].mean()
    std_f1 = df["weighted_f1"].std()

    print("\n--- DATASET SUMMARY ---")
    print(f"Mean Weighted F1: {mean_f1:.4f}")
    print(f"Std Dev:           {std_f1:.4f}")
    print(f"Total Samples:     {len(df)}")

    print("\n--- LOWEST F1 SAMPLES---")
    pd.set_option('display.max_rows', 50)
    print(df.head(30).to_string(index=False))
    df.to_csv("report.csv")
    return df

def calculate_weighted_f1(pred, target, num_classes):
    f1_sum = 0.0
    total_support = 0.0
    
    for cls in range(1, num_classes + 1):
        p_mask = (pred == cls)
        t_mask = (target == cls)
        
        tp = (p_mask & t_mask).sum().float()
        fp = (p_mask & ~t_mask).sum().float()
        fn = (~p_mask & t_mask).sum().float()
        
        support = t_mask.sum().float()
        
        if support > 0:
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
            
            f1_sum += f1 * support
            total_support += support
            
    return (f1_sum / total_support).item() if total_support > 0 else 0.0


    
def serve_gallery(model, loader, ids):
    model.eval()
    model.cuda()
    import math
    collected_plots = []

    with torch.no_grad():
        for batch in tqdm(loader):
            image_ids = batch["image_id"]
            for i, img_id in enumerate(image_ids):
                curr_id = img_id.item() if torch.is_tensor(img_id) else img_id
                
                if curr_id in ids:
                    x = batch["conditioned_input"][i:i+1].cuda()
                    y = batch["label"][i:i+1].cuda()
                    
                    logits = model.generator(x)
                    probs = torch.sigmoid(logits)
                    
                    img_np = batch.get("image", x)[i, 0].cpu().numpy()
                    side = "L" if batch["side"][i, 0, 0, 0] == 0 else "R"

                    def to_map(tensor):
                        m = torch.argmax(tensor, dim=0) + 1
                        mask = (tensor.max(dim=0)[0] > 0.5)
                        return (m * mask).cpu().numpy()

                    collected_plots.append({
                        "id": curr_id,
                        "side": side,
                        "img": img_np,
                        "gt": to_map(y[0]),
                        "pred": to_map(probs[0])
                    })

    if not collected_plots:
        print("No matching IDs found in loader.")
        return

    num_samples = len(collected_plots)
    cols = 4
    rows = math.ceil((num_samples * 2) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    fig.suptitle(f"Audit Grid", fontsize=20)
    axes = axes.flatten()

    for idx, sample in enumerate(collected_plots):
        ax_gt = axes[idx * 2]
        ax_gt.imshow(sample["img"], cmap='gray')
        ax_gt.imshow(np.ma.masked_where(sample["gt"] == 0, sample["gt"]), 
                     cmap='tab20', alpha=0.5, vmin=1, vmax=20)
        ax_gt.set_title(f"ID:{sample['id']} {sample['side']} (GT)")
        ax_gt.axis('off')

        ax_pred = axes[idx * 2 + 1]
        ax_pred.imshow(sample["img"], cmap='gray')
        ax_pred.imshow(np.ma.masked_where(sample["pred"] == 0, sample["pred"]), 
                       cmap='tab20', alpha=0.5, vmin=1, vmax=20)
        ax_pred.set_title(f"ID:{sample['id']} (Pred)")
        ax_pred.axis('off')

    for ax in axes[num_samples * 2:]:
        ax.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

if __name__ == "__main__":
    model = UNetModule.load_from_checkpoint(CHECKPOINT_PATH)
    model.eval().cuda()

    datamodule = ARCADEDataModule(data_root=DATA_DIR) 
    datamodule.setup()
    train_loader = datamodule.val_dataloader()
    fast_audit(model, datamodule.train_dataloader())
    fast_audit(model, datamodule.val_dataloader())

    serve_gallery(model, train_loader, [50, 65, 200, 181, 47, 182, 36, 136, 128, 141, 139, 60, 165])
    # serve_gallery(model, train_loader, [861, 661, 310, 137, 787, 904])
