import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import json
from pathlib import Path
from scipy import stats

def extract_side_from_meta(dir_path):
    """Determines if the projection is RAO (Right) or LAO (Left) from metadata."""
    meta_path = Path(dir_path) / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        # Primary angle: Negative is RAO (Right), Positive is LAO (Left)
        alpha = float(meta.get("alpha", meta.get("primary_angle", meta.get("LAO_RAO", 0.0))))
        if 0 < abs(alpha) <= 3.15: alpha = np.degrees(alpha)
        
        if alpha > 5: return "LAO (Left View)"
        if alpha < -5: return "RAO (Right View)"
        return "AP (Center)"
    except:
        return None

def plot_left_right_analysis(csv_path):
    print(f"Reading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # 1. ANATOMICAL ANALYSIS (RCA vs LCA Branches)
    # Right = 1-8, Left = 9-25
    rca_cols = [f"class_{i}_f1" for i in range(1, 9)]
    lca_cols = [f"class_{i}_f1" for i in range(9, 26)]
    
    anatomical_data = []
    for _, row in df.iterrows():
        # Using .get() or checking existence to avoid KeyErrors
        rca_f1s = [row[c] for c in rca_cols if c in row and pd.notna(row[c])]
        lca_f1s = [row[c] for c in lca_cols if c in row and pd.notna(row[c])]
        
        if rca_f1s:
            anatomical_data.append({"Side": "RCA (Right)", "F1": np.mean(rca_f1s)})
        if lca_f1s:
            anatomical_data.append({"Side": "LCA (Left)", "F1": np.mean(lca_f1s)})
            
    ana_df = pd.DataFrame(anatomical_data)

    # 2. PROJECTIONAL ANALYSIS (RAO vs LAO Viewpoints)
    projection_data = []
    for _, row in df.iterrows():
        side = extract_side_from_meta(row['dir_path'])
        if side and side != "AP (Center)":
            projection_data.append({"Projection": side, "F1": row["fg_mean_f1"]})
            
    # Initialize with columns to prevent Seaborn errors if data is missing
    proj_df = pd.DataFrame(projection_data, columns=["Projection", "F1"])

    # Check for empty data
    if ana_df.empty and proj_df.empty:
        print("❌ ERROR: No data found for plotting. Check your metadata paths.")
        return

    # --- VISUALIZATION ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax1 = plt.subplots(1, 1, figsize=(16, 7))
    plt.subplots_adjust(wspace=0.3)

    # Plot 1: Anatomical
    if not ana_df.empty:
        sns.boxplot(x="Side", y="F1", data=ana_df, ax=ax1, palette="pastel", width=0.4)
        sns.stripplot(x="Side", y="F1", data=ana_df, ax=ax1, color="black", alpha=0.2, size=3)
        ax1.set_title("RCA vs. LCA Segments for Convnext v2 Deeplab", fontweight='bold', fontsize=14)
        ax1.set_ylim(0, 1)
    else:
        ax1.text(0.5, 0.5, "No Anatomical Data Found", ha='center')

    # Plot 2: Projectional
    
    # Stat annotations
    for d_tmp, col, ax in [(ana_df, "Side", ax1)]:
        if not d_tmp.empty and len(d_tmp[col].unique()) == 2:
            g1 = d_tmp[d_tmp[col] == d_tmp[col].unique()[0]]["F1"]
            g2 = d_tmp[d_tmp[col] == d_tmp[col].unique()[1]]["F1"]
            _, p = stats.ttest_ind(g1, g2, nan_policy='omit')
            ax.annotate(f'p = {p:.4f}', xy=(0.5, 0.05), xycoords='axes fraction', 
                        ha='center', fontsize=12, fontweight='bold', bbox=dict(boxstyle="round", fc="white", ec="0.5"))

    plt.savefig("side_analysis_report.png", dpi=300, bbox_inches='tight')
    print("✅ Report generated: side_analysis_report.png")
    plt.show()

if __name__ == "__main__":
    # Ensure the CSV filename matches exactly
    csv_file = "results_semantic_seg_cardiag (baseline_convnextv2_deeplab)-best.csv"
    plot_left_right_analysis(csv_file)