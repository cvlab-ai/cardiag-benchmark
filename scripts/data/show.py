import matplotlib.pyplot as plt
import numpy as np
import torch
from angio_3dmatch.data.lightning import ARCADEDataModule
from pathlib import Path

def test_ucnet_overlay():
    data_root = Path("data/arcade_challenge_datasets")
    dm = ARCADEDataModule(data_root=data_root, batch_size=2)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    img = batch["image"][0, 0].cpu().numpy()         # [H, W]
    labels = batch["label"][0].cpu()                 # [20, H, W]
    label_map = torch.zeros((512, 512))
    for i in range(20):
        label_map[labels[i] > 0.5] = i + 1
    label_map = label_map.numpy()

    plt.figure(figsize=(12, 12))
    
    plt.imshow(img, cmap='gray')
    
    masked_label_map = np.ma.masked_where(label_map == 0, label_map)
    
    plt.imshow(masked_label_map, cmap='tab20', alpha=0.6)
    
    segment_names = [
        "RCA Prox", "RCA Mid", "RCA Dist", "Post Desc (RCA)", "Left Main",
        "LAD Prox", "LAD Mid", "LAD Apical", "1st Diag", "1st Diag a",
        "Prox CX", "Intermed", "OM a", "Dist CX", "L-PostLat",
        "L-PostLat a", "PostLat RCA", "PostLat RCA a", "OM b", "L-PostLat b"
    ]
    
    from matplotlib.lines import Line2D
    cmap = plt.get_cmap('tab20')
    legend_elements = [
        Line2D([0], [0], color=cmap(i/20), lw=4, label=f"{i+1}: {name}")
        for i, name in enumerate(segment_names)
    ]
    
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1), 
               fontsize='small', title="Coronary Segments")
    
    plt.title("UCNet Instance Segmentation Overlay (20 Segments)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_ucnet_overlay()