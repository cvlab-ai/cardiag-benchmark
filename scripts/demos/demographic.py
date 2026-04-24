import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json
from pathlib import Path

def demographics(csv_path, extra_json_path="extra.json", target_metric="fg_mean_f1", output_name="age_sex_performance.png"):
    print("Ładuję dane i mapuję w locie...")
    
    # 1. Wczytaj główne pliki
    df = pd.read_csv(csv_path)
    with open(extra_json_path, "r") as f:
        extra_index = json.load(f)
        
    ages, sexes = [], []

    # 2. Iteracja po CSV -> wejście w metadata.json -> lookup w extra.json
    for _, row in df.iterrows():
        meta_path = Path(row['dir_path']) / "metadata.json"
        
        age, sex = None, None
        
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
            
            # Pobierz ID w formacie <EXAM ID>/<PROJ ID>
            proj_id = meta.get("id")
            
            # Mapowanie z indeksu
            if proj_id and proj_id in extra_index:
                age = extra_index[proj_id].get("patient_age")
                sex = extra_index[proj_id].get("patient_sex")
                
        ages.append(age)
        sexes.append(sex)

    df['patient_age'] = ages
    df['patient_sex'] = sexes

    df_clean = df.dropna(subset=[target_metric, 'patient_age']).copy()
    df_clean['patient_sex'] = df_clean['patient_sex'].astype(str).str.strip().str.upper()
    
    plot_df = df_clean[df_clean['patient_sex'].isin(['M', 'F'])]

    if plot_df.empty:
        return

    # 4. Generowanie wykresu
    sns.set_theme(style="whitegrid")
    
    g = sns.lmplot(
        data=plot_df,
        x='patient_age',
        y=target_metric,
        hue='patient_sex',
        palette={'M': '#3498db', 'F': '#e74c3c'},
        markers=['o', 's'],
        # scatter_kws={'alpha': 0.65, 's': 90, 'edgecolor': 'white', 'linewidth': 1},
        # line_kws={'linewidth': 3},
        height=7,
        aspect=1.4,
        legend=False
    )

    # 5. Formatowanie
    ax = g.ax
    ax.set_title(f"Patient Age and Sex vs $F_1$", fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel("Age", fontsize=14, fontweight='bold')
    ax.set_ylabel("$F_1^{(m)}$", fontsize=14, fontweight='bold')
    
    ax.legend(title='Sex', title_fontsize='13', fontsize='12', loc='lower left', frameon=True, shadow=True)
    ax.set_xlim(plot_df['patient_age'].min() - 5, plot_df['patient_age'].max() + 5)
    
    plt.tight_layout()
    plt.savefig(output_name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

if __name__ == "__main__":
    demographics(
        csv_path="results_semantic_seg_cardiag (baseline_convnextv2_deeplab)-best.csv", 
        extra_json_path="extra.json",
        target_metric="fg_mean_f1"
    )