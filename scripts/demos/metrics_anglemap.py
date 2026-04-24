import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from scipy import stats

# 1. DEFINE STANDARD CLINICAL VIEWPOINTS (RAO/LAO, CRA/CAU)
CLINICAL_VIEWS = {
    "AP": (0, 0),
    "LAO Cranial": (30, 30),
    "RAO Cranial": (-30, 30),
    "Spider (LAO/CAU)": (45, -30),
    "RAO Caudal": (-30, -20),
    "LAO Straight": (30, 0),
    "RAO Straight": (-30, 0),
    "Left Lateral": (90, 0),
    "Right Lateral": (-90, 0),
    "AP Cranial": (0, 30),
    "AP Caudal": (0, -30),
}

def extract_angle(meta_dict, possible_keys):
    for key in possible_keys:
        if key in meta_dict:
            val = meta_dict[key]
            if val is not None and str(val).strip() != "":
                try: return float(val)
                except: continue
    return 0.0

def find_nearest_view(alpha, beta):
    """Assigns a coordinate to the closest standard clinical view."""
    best_view = "Other"
    min_dist = float('inf')
    for name, coords in CLINICAL_VIEWS.items():
        dist = np.sqrt((alpha - coords[0])**2 + (beta - coords[1])**2)
        if dist < min_dist:
            min_dist = dist
            best_view = name
    return best_view, CLINICAL_VIEWS[best_view][0], CLINICAL_VIEWS[best_view][1]

def generate_clinical_view_map(
    csv_path, 
    output_name="angle_f1_heatmap.png",
    target_metric="fg_mean_f1",
    bubble_scale=1200 
):
    print(f"Loading results from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    alphas, betas, metrics, view_names = [], [], [], []

    # 1. Match Data to Clinical Anchors
    for _, row in df.iterrows():
        dir_path = Path(row['dir_path'])
        meta_path = dir_path / "metadata.json"
        if not meta_path.exists(): continue
            
        with open(meta_path, "r") as f:
            try: meta = json.load(f)
            except: continue

        a = extract_angle(meta, ["alpha", "primary_angle", "LAO_RAO"])
        b = extract_angle(meta, ["beta", "secondary_angle", "CRA_CAU"])

        # Degree correction
        if 0 < abs(a) <= 3.15: a = np.degrees(a)
        if 0 < abs(b) <= 3.15: b = np.degrees(b)

        if pd.notna(row[target_metric]):
            v_name, v_alpha, v_beta = find_nearest_view(a, b)
            view_names.append(v_name)
            alphas.append(v_alpha)
            betas.append(v_beta)
            metrics.append(row[target_metric])

    plot_df = pd.DataFrame({'view': view_names, 'alpha': alphas, 'beta': betas, 'metric': metrics})
    global_mean = plot_df['metric'].mean()
    print(f"Global Avg Performance: {global_mean:.4f}")

    # 2. Aggregate by View
    view_stats = []
    for name in plot_df['view'].unique():
        subset = plot_df[plot_df['view'] == name]
        n = len(subset)
        if n < 2: continue # Ignore views with almost zero data
        
        mean_v = subset['metric'].mean()
        
        # Significance Test
        _, p_val = stats.ttest_1samp(subset['metric'], global_mean)
        
        view_stats.append({
            'name': name,
            'alpha': subset['alpha'].iloc[0],
            'beta': subset['beta'].iloc[0],
            'n': n,
            'mean': mean_v,
            'sig_star': "★" if p_val < 0.05 else ""
        })
    
    grouped = pd.DataFrame(view_stats)

    # 3. Plotting
    plt.style.use('seaborn-v0_8-white')
    fig, ax = plt.subplots(figsize=(15, 11))
    
    # Expand limits for clinical range
    ax.set_xlim(-110, 110); ax.set_ylim(-60, 60)
    ax.axhline(0, color='black', lw=1.5, alpha=0.3)
    ax.axvline(0, color='black', lw=1.5, alpha=0.3)
    ax.grid(True, linestyle=':', alpha=0.5)
    
    # Static Quadrant Labels
    ax.text(105, 2, "LAO (+)", fontweight='bold', ha='right', fontsize=12)
    ax.text(-105, 2, "RAO (-)", fontweight='bold', ha='left', fontsize=12)
    ax.text(2, 55, "CRA (+)", fontweight='bold', va='top', fontsize=12)
    ax.text(2, -55, "CAU (-)", fontweight='bold', va='bottom', fontsize=12)

    # Draw Bubbles
    scatter = ax.scatter(
        grouped['alpha'], grouped['beta'],
        s=grouped['n'] * bubble_scale,
        c=grouped['mean'],
        cmap='RdYlGn', 
        alpha=0.85, edgecolors='black', linewidths=1.8, zorder=4
    )

    # Label with Name + Metric + Significance
    for _, row in grouped.iterrows():
        # Clean label positioning
        label = f"{row['name']}\n{row['sig_star']}{row['mean']:.2f} (n={row['n']})"
        ax.text(row['alpha'], row['beta'], label,
                ha='center', va='center', fontsize=9, fontweight='bold', 
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'),
                zorder=5)

    # 4. Final Touches
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02, shrink=0.7)
    cbar.set_label(f'Mean {target_metric}', fontweight='bold', fontsize=12)
    

    plt.suptitle("Mambaunet", fontsize=22, fontweight='bold', y=0.96)

    plt.savefig(output_name, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Success! Plot saved as {output_name}")
    plt.show()

if __name__ == "__main__":
    generate_clinical_view_map(
        csv_path="results_semantic_seg_cardiag (baseline_mambaunet)-best.csv",
        bubble_scale=1500 # Adjusted for maximum readability
    )