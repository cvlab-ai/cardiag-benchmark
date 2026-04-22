import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path

from angio_3dmatch.data.cardiag.lightning import CARDIAGDataModule

CLASS_NAMES = {
    1: "01", 2: "02", 3: "03", 4: "04", 5: "16",
    6: "16a", 7: "16b", 8: "16c", 9: "05", 10: "06",
    11: "07", 12: "08", 13: "09", 14: "09a", 15: "10",
    16: "10a", 17: "11", 18: "12", 19: "12a", 20: "12b",
    21: "13", 22: "14", 23: "14a", 24: "14b", 25: "15",
    26: "catheter"
}

def analyze_cardiag_dataset(data_root="data/stratified/clean"):
    dm = CARDIAGDataModule(data_root, batch_size=1, num_workers=4)
    dm.setup(stage=None)
    
    all_datasets = torch.utils.data.ConcatDataset([dm.train_ds, dm.val_ds, dm.test_ds])
    
    stats_records = []

    print(f"Analyzing {len(all_datasets)} images...")
    
    for data in tqdm(all_datasets):
        label = data["label"]
        dir_path = Path(data["dir_path"])
        
        lesion_mask_path = dir_path / "lesion.png"
        image_has_lesion = lesion_mask_path.exists() 
        
        for class_idx in range(1, 26):
            mask = label[class_idx]
            pixel_area = torch.sum(mask).item()
            
            if pixel_area > 0:
                side = "Right" if class_idx <= 8 else "Left"
                
                stats_records.append({
                    "ImageID": dir_path.name,
                    "ClassID": class_idx,
                    "SegmentName": CLASS_NAMES.get(class_idx, str(class_idx)),
                    "PixelArea": pixel_area,
                    "Side": side,
                    "IsDiseased": image_has_lesion
                })

    df = pd.DataFrame(stats_records)
    return df

def generate_paper_plots(df):
    sns.set_theme(style="whitegrid")
    
    plt.figure(figsize=(10, 8))
    segment_counts = df['SegmentName'].value_counts().sort_values(ascending=True)
    sns.barplot(x=segment_counts.values, y=segment_counts.index, palette="viridis")
    plt.title("Frequency of Annotated Segments", fontsize=14)
    plt.xlabel("Total Count in Dataset")
    plt.ylabel("Segment Name")
    plt.tight_layout()
    plt.savefig("segment_counts.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 8))
    order = df.groupby('SegmentName')['PixelArea'].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x='PixelArea', y='SegmentName', order=order, palette="coolwarm", showfliers=False)
    plt.title("Distribution of Segment Sizes (Pixels)", fontsize=14)
    plt.xlabel("Size (Pixels)")
    plt.ylabel("Segment Name")
    plt.tight_layout()
    plt.savefig("segment_sizes.png", dpi=300)
    plt.close()

    disease_stats = df.groupby('SegmentName')['IsDiseased'].value_counts(normalize=True).unstack().fillna(0) * 100
    if True in disease_stats.columns:
        disease_stats = disease_stats.sort_values(by=True, ascending=True)
        
        disease_stats.plot(kind='barh', stacked=True, figsize=(10, 8), color=['#2ecc71', '#e74c3c'])
        plt.title("Percentage of Diseased vs Healthy Instances per Segment", fontsize=14)
        plt.xlabel("Percentage (%)")
        plt.ylabel("Segment Name")
        plt.legend(["Healthy", "Diseased"], loc="upper right")
        plt.xlim(0, 100)
        plt.tight_layout()
        plt.savefig("disease_ratio.png", dpi=300)
        plt.close()

    plt.figure(figsize=(6, 6))
    side_counts = df['Side'].value_counts()
    
    plt.pie(side_counts, labels=side_counts.index, autopct='%1.1f%%', 
            colors=['#3498db', '#e67e22'], startangle=90, wedgeprops=dict(width=0.4, edgecolor='w'))
    plt.title("Ratio of Left vs. Right Coronary Segments", fontsize=14)
    plt.tight_layout()
    plt.savefig("left_right_ratio.png", dpi=300)
    plt.close()
    
    print("✅ All plots saved successfully for your paper!")

if __name__ == "__main__":
    df_stats = analyze_cardiag_dataset("data/stratified/clean")
    
    # Save the raw data to a CSV so you can put exact numbers in your paper text
    df_stats.to_csv("cardiag_segment_statistics.csv", index=False)
    
    generate_paper_plots(df_stats)