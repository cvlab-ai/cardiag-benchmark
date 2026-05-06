import os
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re

CARDIAG_CLASS_MAP = {
    # RCA
    "01": 1, "02":2, "03": 3, "04": 4,
    "16": 5, "16a": 6, "16b": 7, "16c": 8,
    # LCA
    "05": 9,
    # LAD
    "06": 10, "07": 11, "08": 12, "09": 13, "09a": 14, "10": 15, "10a": 16, "11": 17, "12": 18, "12a": 19, "12b": 20,
    # LCX
    "13": 21, "14": 22, "14a": 23, "14b": 24, "15": 25,
    # OTHER
    "catheter": 26,
}

# Segments to completely ignore
SKIP_SEGMENTS = ["12b", "14a", "14b"]

# Reverse map (ID -> Segment Name without prefixes)
REVERSE_MAP = {}
for name, idx in CARDIAG_CLASS_MAP.items():
    if name in SKIP_SEGMENTS:
        continue
    # Capitalize 'catheter', otherwise keep the raw segment string (e.g., "06", "16a")
    REVERSE_MAP[idx] = name.capitalize() if name == "catheter" else name

def format_model_name(raw_name):
    """Aggressively formats the model name and filters out unwanted models."""
    name_lower = str(raw_name).lower()
    
    # 1. Skip mask2former
    if 'mask2former' in name_lower:
        return None
        
    # 2. Format ensembles (replace 'x' with 'Ensemble' and voting mode in brackets)
    if 'soft_voting' in name_lower:
        return "Ensemble (Soft Voting)"
    if 'hard_voting' in name_lower:
        return "Ensemble (Hard Voting)"
    if 'entropy_weighted' in name_lower:
        return "Ensemble (Entropy Weighted)"
        
    # 3. Aggressive regex cleaning for standard models
    clean_name = str(raw_name)
    
    # Strip file extensions and prefixes
    clean_name = re.sub(r'(?i)^results_', '', clean_name)
    clean_name = re.sub(r'(?i)-best\.csv$', '', clean_name)
    clean_name = re.sub(r'(?i)\.csv$', '', clean_name)
    
    # Strip "Semantic Seg Cardiag" (handles spaces, underscores, or no spaces)
    clean_name = re.sub(r'(?i)semantic[_ ]?seg[_ ]?cardiag', '', clean_name)
    
    # Strip "Baseline" and any leading/trailing parentheses
    clean_name = re.sub(r'(?i)\(?\s*baseline\s*', '', clean_name)
    clean_name = clean_name.replace('(', '').replace(')', '')
    
    # Clean up leftover underscores and spaces, then capitalize nicely
    clean_name = clean_name.replace('_', ' ').strip().title()
    
    return clean_name

def main():
    # 1. Find the files
    csv_files = glob.glob('results_semantic_seg_cardiag (*)-best.csv')
    csv_files += ['results_x entropy_weighted.csv', 'results_x soft_voting.csv', 'results_x hard_voting.csv']
    
    if not csv_files:
        print("No CSV files found matching the pattern.")
        return

    aggregated_data = []

    # 2. Extract Data
    for file in csv_files:
        if not os.path.exists(file):
            print(f"Skipping missing file: {file}")
            continue
            
        try:
            df = pd.read_csv(file)
            raw_task_name = df['task'].iloc[0] if 'task' in df.columns else os.path.basename(file)
            
            model_name = format_model_name(raw_task_name)
            
            # If the model name is None, it means it was filtered out (e.g., mask2former)
            if model_name is None:
                continue
            
            # Loop through only our filtered segments
            for class_idx, segment_label in REVERSE_MAP.items():
                col_name = f'class_{class_idx}_f1'
                
                if col_name in df.columns:
                    # Calculate mean, ignoring NaNs
                    mean_val = df[col_name].dropna().mean()
                    
                    aggregated_data.append({
                        'Model': model_name,
                        'Segment': segment_label,
                        'F1_Score': mean_val
                    })
                    
        except Exception as e:
            print(f"Error processing {file}: {e}")

    # 3. Create a DataFrame and Pivot it for the Heatmap
    heatmap_df = pd.DataFrame(aggregated_data)
    
    if heatmap_df.empty:
        print("No class-specific F1 data found to plot.")
        return

    # Pivot: Rows = Models, Columns = Segments, Values = F1 Score
    pivot_df = heatmap_df.pivot(index='Model', columns='Segment', values='F1_Score')
    
    # 4. Sort the columns chronologically by the original Class ID (1 to 26)
    sorted_columns = [REVERSE_MAP[i] for i in range(1, 27) if i in REVERSE_MAP and REVERSE_MAP[i] in pivot_df.columns]
    pivot_df = pivot_df[sorted_columns]
    
    # 5. Sort models (rows) by their average performance across these specific segments
    pivot_df['Mean_Overall'] = pivot_df.mean(axis=1)
    pivot_df = pivot_df.sort_values(by='Mean_Overall', ascending=False)
    pivot_df = pivot_df.drop(columns=['Mean_Overall'])

    # 6. Plot the Heatmap
    plt.figure(figsize=(20, 10))
    
    # Using 'RdYlGn' colormap (Red = bad, Yellow = okay, Green = good)
    ax = sns.heatmap(pivot_df, 
                     annot=True,      
                     fmt=".2f",       
                     cmap="RdYlGn",   
                     linewidths=.5,   
                     cbar_kws={'label': '$F_1$'})
    
    plt.title('$F_1$ Score by SYNTAX', fontsize=18, pad=20)
    plt.xlabel('Segment', fontsize=14)
    plt.ylabel('Model', fontsize=14)
    
    # Rotate x labels so they are readable without prefixes
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    
    # Visually distinguish the Ensemble rows
    for label in ax.get_yticklabels():
        if "Ensemble" in label.get_text():
            label.set_weight("bold")
            label.set_color("darkblue")
            label.set_fontsize(12)
            
    plt.tight_layout()
    
    # Save and show
    output_filename = 'segment_performance_heatmap.png'
    plt.savefig(output_filename, dpi=300)
    print(f"Heatmap saved to {output_filename}")
    plt.show()

if __name__ == "__main__":
    main()