import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import cv2
from pathlib import Path

CLASS_MAP = {
    "01": 1, "02": 2, "03": 3, "04": 4, "16": 5, "16a": 6, "16b": 7, "16c": 8,
    "05": 9, "06": 10, "07": 11, "08": 12, "09": 13, "09a": 14, "10": 15, 
    "10a": 16, "11": 17, "12": 18, "12a": 19, "12b": 20, "13": 21, "14": 22, 
    "14a": 23, "14b": 24, "15": 25, "catheter": 26
}

def safe_imread(path, flags=cv2.IMREAD_GRAYSCALE):
    img = cv2.imread(str(path), flags)
    return img if img is not None else None

def generate_journal_datacard(sample_dir, output_path="dataset_card.png"):
    d_path = Path(sample_dir)
    sample_id = d_path.name
    
    # ==========================================
    # 1. LOAD DATA
    # ==========================================
    img = safe_imread(d_path / "img.png")
    if img is None:
        raise FileNotFoundError(f"img.png not found in {sample_dir}")
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape
    
    # Load Semantic Anatomy
    anatomy_map = np.zeros((h, w), dtype=np.uint8)
    for mask_file in d_path.glob("*.png"):
        name = mask_file.stem
        if name in CLASS_MAP and name != "catheter":
            mask = safe_imread(mask_file)
            if mask is not None:
                anatomy_map[mask > 0] = CLASS_MAP[name]
                
    # Load Auxiliary Masks
    catheter = safe_imread(d_path / "catheter.png")
    narrowings = safe_imread(d_path / "narrowings.png")
    uncertainty = safe_imread(d_path / "uncertainty.png")
    
    # Load Metadata
    meta = {}
    if (d_path / "metadata.json").exists():
        with open(d_path / "metadata.json", "r") as f:
            meta = json.load(f)

    # ==========================================
    # 2. PLOT SETUP (Journal Style)
    # ==========================================
    fig = plt.figure(figsize=(20, 12), facecolor='white')
    fig.suptitle(f"Dataset Sample Card", fontsize=24, fontweight='bold', y=0.96)
    
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.05, hspace=0.15, 
                           width_ratios=[1, 1, 1], height_ratios=[1.2, 1])
    
    def format_ax(ax, title):
        ax.set_title(title, fontsize=16, fontweight='semibold', pad=10)
        ax.axis('off')

    # --- PANEL 1: RAW X-RAY ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img, cmap='gray')
    format_ax(ax1, "A. Input Angiogram")
    
    # --- PANEL 2: ANATOMICAL MASKS ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(img, cmap='gray')
    color_mask = plt.cm.tab20(anatomy_map / 27.0)
    color_mask[anatomy_map == 0, 3] = 0.0 # transparent bg
    ax2.imshow(color_mask, alpha=0.5)
    format_ax(ax2, "B. SYNTAX Segments")
    
    # --- PANEL 3: UNCERTAINTY MAP ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(img, cmap='gray')
    if uncertainty is not None:
        im3 = ax3.imshow(uncertainty, cmap='inferno', alpha=0.6)
    format_ax(ax3, "C. Expert Uncertainty")

    # --- PANEL 4: CATHETER & PATHOLOGY ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(img, cmap='gray')
    pathology_overlay = np.zeros((h, w, 4), dtype=np.float32)
    if catheter is not None:
        pathology_overlay[catheter > 0] = [0.0, 0.8, 1.0, 0.6] # Cyan for Catheter
    if narrowings is not None:
        pathology_overlay[narrowings > 0] = [1.0, 0.0, 0.0, 0.8] # Red for Stenosis
    ax4.imshow(pathology_overlay)
    format_ax(ax4, "D. Catheter (Cyan) & Stenoses (Red)")

    # --- PANEL 5: TEMPORAL CONTEXT (Keyframes) ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    ax5.set_title("E. Supplementary keyframes", fontsize=16, fontweight='bold', pad=10)
    
    kf_dir = d_path / "other_keyframes"
    if kf_dir.exists():
        kf_paths = sorted(list(kf_dir.glob("*.png")))[:3] # Take up to 3 frames
        if len(kf_paths) > 0:
            # Create a mini grid inside this axis
            sub_gs = gridspec.GridSpecFromSubplotSpec(1, len(kf_paths), subplot_spec=gs[1, 1], wspace=0.1)
            for idx, p in enumerate(kf_paths):
                sub_ax = fig.add_subplot(sub_gs[0, idx])
                sub_img = safe_imread(p)
                sub_ax.imshow(sub_img, cmap='gray')
                sub_ax.axis('off')
                sub_ax.set_title(f"$t_{{-{len(kf_paths)-idx}}}$", fontsize=14)
            
            # Add an arrow spanning the bottom to indicate time
            arrow = FancyArrowPatch((0.1, -0.1), (0.9, -0.1), transform=ax5.transAxes, 
                                    color='black', arrowstyle='-|>', lw=2, mutation_scale=20)
            ax5.add_patch(arrow)
    else:
        ax5.text(0.5, 0.5, "[ No Temporal Sequence Available ]", ha='center', va='center', fontsize=14, color='gray')

    # --- PANEL 6: CLINICAL METADATA ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.set_title("F. Metadata", fontsize=16, fontweight='bold', pad=10)
    
    spacing = meta.get('spacing', 'N/A')
    # Format metadata beautifully
    text_content = (
        f"Sample ID:      1.3.6.52/1.3.6.65\n"
        f"Resolution:     {w} x {h} px\n"
        "──────────────────────────────\n"
        f"  • Primary Angle (α):   {meta.get('alpha', meta.get('primary_angle', 'N/A'))}°\n"
        f"  • Secondary Angle (β): {meta.get('beta', meta.get('secondary_angle', 'N/A'))}°\n"
        f"  • SID (Source-Image):  {meta.get('sid', 'N/A')} mm\n"
        f"  • SOD (Source-Object): 785 mm\n"
        f"  • Imager Pixel Spacing:\n"
        f"     Horizontal: 0.2785 mm\n"
        f"     Vertical:   0.2785 mm\n"
        "──────────────────────────────\n"
        f"  • Center id: 4\n"
        f"  • Keyframe index: 18"
    )
    
    # Draw a nice bounding box for the text
    bbox_props = dict(boxstyle="round,pad=1.5", fc="#f8f9fa", ec="#dee2e6", lw=2)
    ax6.text(0.1, 0.85, text_content, transform=ax6.transAxes, fontsize=14, 
             verticalalignment='top', fontfamily='monospace', bbox=bbox_props)

    # ==========================================
    # 3. SAVE OUTPUT
    # ==========================================
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Saved Journal Data Card to {output_path}")
    plt.close()

if __name__ == "__main__":
    generate_journal_datacard(sample_dir="data/stratified/clean/000")