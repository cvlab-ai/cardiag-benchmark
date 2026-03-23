import matplotlib.pyplot as plt
import torch

from angio_3dmatch.data.lightning import ARCADEDataModule


def diagnose_vesselness(train_dataset, sample_idx=0):
    """
    Pulls a sample from the MONAI dataset and plots the Frangi output.
    """
    print(f"Fetching sample {sample_idx}...")
    sample = train_dataset[sample_idx]
    
    img = sample["image"][0].cpu().numpy()
    vess = sample["image_vesselness"][0].cpu().numpy()
    
    print(f"Image stats -> Min: {img.min():.3f}, Max: {img.max():.3f}")
    print(f"Frangi stats -> Min: {vess.min():.3f}, Max: {vess.max():.3f}")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Original X-Ray (Post-Augmentation)")
    axes[0].axis('off')
    
    axes[1].imshow(vess, cmap='magma')
    axes[1].set_title("Frangi Vesselness Map")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()


dm = ARCADEDataModule("data/arcade_challenge_datasets")
dm.setup()
diagnose_vesselness(dm.train_ds, sample_idx=0)
