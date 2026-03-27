import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from angio_3dmatch.data.lightning import ARCADEDataModule

import matplotlib
matplotlib.use('WebAgg')
matplotlib.rcParams['webagg.port'] = 2137
matplotlib.rcParams['webagg.address'] = '0.0.0.0'
matplotlib.rcParams['webagg.open_in_browser'] = False

def generate_triage_gallery(val_dataset, output_dir="cleanup_val"):
    """
    Dumps the validation set as PNGs with brightly colored ground truth overlays.
    Uses the original MONAI source filename for perfect traceability.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating triage gallery for {len(val_dataset)} samples...")
    
    for idx in tqdm(range(len(val_dataset))): # Removed the hardcoded 3!
        item = val_dataset[idx]
        image_id = item["image_id"]
        
        img_tensor = item["image"].squeeze() if "image" in item else item["conditioned_input"].squeeze()
        lbl_tensor = item["label"].squeeze()
        
        if img_tensor.ndim == 3 and img_tensor.shape[0] < 10:
            img_tensor = img_tensor[0]
            
        if lbl_tensor.ndim == 3 and lbl_tensor.shape[0] > 1:
            lbl_indices = torch.argmax(lbl_tensor, dim=0)
        else:
            lbl_indices = lbl_tensor
            
        lbl_np = lbl_indices.numpy()
        img_np = img_tensor.numpy()
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(img_np, cmap='gray')
        axes[0].set_title("Raw Image")
        axes[0].axis('off')
        axes[1].imshow(img_np, cmap='gray')
        axes[1].imshow(np.ma.masked_where(lbl_np == 0, lbl_np), 
                       cmap='tab20', alpha=0.6, vmin=1, vmax=16) 
        axes[1].set_title("Multi-Class Ground Truth")
        axes[1].axis('off')
        
        filepath = os.path.join(output_dir, f"{image_id}_triage.png")
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close(fig) 
        
    print(f"Done! Open '{output_dir}/' in your file explorer and delete the ugly ones.")

dm = ARCADEDataModule("data/arcade_challenge_datasets")
dm.setup()

generate_triage_gallery(val_dataset=dm.val_ds)

