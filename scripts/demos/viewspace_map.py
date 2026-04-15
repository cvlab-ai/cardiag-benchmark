import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from tqdm import tqdm

CLASS_MAP = {
    "01": 1, "02": 2, "03": 3, "04": 4, "16": 5, "16a": 6, "16b": 7, "16c": 8,
    "05": 9, "06": 10, "07": 11, "08": 12, "09": 13, "09a": 14, "10": 15, 
    "10a": 16, "11": 17, "12": 18, "12a": 19, "12b": 20, "13": 21, "14": 22, 
    "14a": 23, "14b": 24, "15": 25, "catheter": 26
}

def reconstruct_label_map(sample_path, shape):
    label_map = np.zeros(shape, dtype=np.uint8)
    for mask_file in sample_path.glob("*.png"):
        name = mask_file.stem
        if name in CLASS_MAP:
            idx = CLASS_MAP[name]
            mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                label_map[mask > 0] = idx
    return label_map

def extract_angle(meta_dict, possible_keys):
    """Safely extracts angle, handling strings and missing keys."""
    for key in possible_keys:
        if key in meta_dict:
            val = meta_dict[key]
            if val is not None and str(val).strip() != "":
                return float(val)
    return 0.0 # Fallback

def generate_xray_view_space_map(
    data_root="data/stratified/clean", 
    num_samples=40, 
    output_name="view_space_xrays.png",
    mask_alpha=0.5,
    crop_padding=30
):
    data_path = Path(data_root)
    all_dirs = [d for d in data_path.iterdir() if d.is_dir() and (d / "metadata.json").exists()]
    
    np.random.seed(42)
    selected_dirs = np.random.choice(all_dirs, min(num_samples, len(all_dirs)), replace=False)

    fig, ax = plt.subplots(figsize=(22, 14))
    
    # Grid setup
    ax.set_xlim(-110, 110) 
    ax.set_ylim(-60, 60)   
    
    ax.spines['bottom'].set_position('zero')
    ax.spines['left'].set_position('zero')
    ax.spines['top'].set_color('none')
    ax.spines['right'].set_color('none')
    
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_xticks([-90, -60, -30, 30, 60, 90])
    ax.set_yticks([-45, -30, -15, 15, 30, 45])
    
    ax.text(105, 2, r"LAO (+)", fontsize=14, fontweight='bold', ha='center')
    ax.text(-105, 2, r"RAO (-)", fontsize=14, fontweight='bold', ha='center')
    ax.text(2, 55, r"CRA (+)", fontsize=14, fontweight='bold', va='center')
    ax.text(2, -55, r"CAU (-)", fontsize=14, fontweight='bold', va='center')
    
    ax.text(80, 45, "LAO / CRA", alpha=0.15, fontsize=30, fontweight='bold', ha='center', va='center')
    ax.text(-80, 45, "RAO / CRA", alpha=0.15, fontsize=30, fontweight='bold', ha='center', va='center')
    ax.text(80, -45, "LAO / CAU", alpha=0.15, fontsize=30, fontweight='bold', ha='center', va='center')
    ax.text(-80, -45, "RAO / CAU", alpha=0.15, fontsize=30, fontweight='bold', ha='center', va='center')
    
    ax.scatter(0, 0, s=100, color='black', marker='x', zorder=5)
    ax.text(3, 3, "AP View (0,0)", fontsize=12, fontweight='bold')

    fig.suptitle("X-Ray projections & Angles in CARDIAG", fontsize=24, fontweight='bold', y=0.95)

    for d in tqdm(selected_dirs, desc="Generating X-Ray Map"):
        with open(d / "metadata.json", "r") as f:
            meta = json.load(f)
        
        # 1. BULLETPROOF EXTRACTION
        alpha_angle = extract_angle(meta, ["alpha", "primary_angle", "LAO_RAO", "angle1"])
        beta_angle = extract_angle(meta, ["beta", "secondary_angle", "CRA_CAU", "angle2"])

        # 2. RADIAN TO DEGREE CONVERSION (If max angle is suspiciously small)
        if 0 < abs(alpha_angle) <= 3.2:
            alpha_angle = np.degrees(alpha_angle)
        if 0 < abs(beta_angle) <= 3.2:
            beta_angle = np.degrees(beta_angle)

        # Print to console so you can verify they are spreading out!
        print(f"Plotting {d.name} at Alpha: {alpha_angle:.1f}, Beta: {beta_angle:.1f}")

        # Check if they are all still 0
        if alpha_angle == 0 and beta_angle == 0:
            print(f"⚠️ WARNING: {d.name} has 0,0 coordinates. Check your JSON keys!")

        img = cv2.imread(str(d / "img.png"), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        label_map = reconstruct_label_map(d, img.shape)
        
        # Skip if no vessels are labeled
        if np.max(label_map) == 0:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
        img_rgb = img_rgb.astype(np.float32) / 255.0
        
        color_mask = plt.cm.tab20(label_map / 27.0)
        
        fg_indices = label_map > 0
        blended = img_rgb.copy()
        blended[fg_indices] = (1.0 - mask_alpha) * img_rgb[fg_indices] + (mask_alpha) * color_mask[fg_indices]
        
        coords = np.argwhere(fg_indices)
        if coords.size > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            
            y_min = max(0, y_min - crop_padding)
            y_max = min(img.shape[0], y_max + crop_padding)
            x_min = max(0, x_min - crop_padding)
            x_max = min(img.shape[1], x_max + crop_padding)
            
            thumbnail = blended[y_min:y_max, x_min:x_max]
            
            jitter_alpha = alpha_angle + np.random.uniform(-1, 1)
            jitter_beta = beta_angle + np.random.uniform(-1, 1)

            imagebox = OffsetImage(thumbnail, zoom=0.15) 
            ab = AnnotationBbox(
                imagebox, 
                (jitter_alpha, jitter_beta), 
                frameon=True, 
                bboxprops=dict(edgecolor='#333333', lw=1.5, alpha=0.9) 
            )
            ax.add_artist(ab)
            ax.scatter(jitter_alpha, jitter_beta, s=20, color='#ff0044', zorder=4, edgecolors='white', lw=0.5, alpha=0)

    plt.savefig(output_name, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"--- Saved Centered View-Space Map to {output_name} ---")
    plt.close()

if __name__ == "__main__":
    generate_xray_view_space_map()