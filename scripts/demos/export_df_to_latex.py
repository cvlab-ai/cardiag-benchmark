import pandas as pd
import numpy as np

def clean_model_name(raw_name):
    # Remove standard prefixes/suffixes
    name = str(raw_name).replace("semantic_seg_cardiag (baseline_", "").replace(")-best", "")
    
    is_ensemble = False
    if name.startswith("ENSEMBLE:") or name.startswith("x "):
        is_ensemble = True
        name = name[2:] # Strip the "x " or "x_" prefix
        
    name = name.replace("_", " ").title()
    return name, is_ensemble

def generate_full_latex_tabular(df, metrics_to_include, output_name="results_table.tex"):
    min_is_best = ["fg_mean_hd95", "diameter_error"] 

    # 1. Clean names and separate the models into two DataFrames
    df_clean = df.copy()
    cleaned_info = df_clean['task'].apply(clean_model_name)
    df_clean['clean_name'] = [x[0] for x in cleaned_info]
    df_clean['is_ensemble'] = [x[1] for x in cleaned_info]
    
    df_main = df_clean[~df_clean['is_ensemble']]
    df_ens = df_clean[df_clean['is_ensemble']]

    # 2. Pre-calculate the "Best" values using ONLY the main models
    best_values = {}
    for prefix in metrics_to_include.keys():
        mean_col = f"{prefix}_mean"
        if mean_col in df_main.columns:
            valid_data = df_main[mean_col].dropna()
            if not valid_data.empty:
                if prefix in min_is_best:
                    best_values[prefix] = valid_data.min()
                else:
                    best_values[prefix] = valid_data.max()

    num_cols = 1 + len(metrics_to_include)
    alignment = "l" + "r" * (num_cols - 1)
    
    with open(output_name, 'w', encoding='utf-8') as f:
        f.write(f"\\begin{{tabular}}{{{alignment}}}\n")
        f.write("\\hline\n")
        
        # Header Row
        headers = ["Model"] + list(metrics_to_include.values())
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\hline\n")
        
        # Helper function to write rows
        def write_rows(subset_df, check_best=True):
            for _, row in subset_df.iterrows():
                row_data = [row['clean_name']]
         
                for prefix in metrics_to_include.keys():
                    mean_col = f"{prefix}_mean"
                    ci_col = f"{prefix}_ci95"
                    
                    if mean_col in subset_df.columns and pd.notna(row[mean_col]):
                        m_val = row[mean_col]
                        # Handle cases where ci95 might be missing
                        c_val = row[ci_col] if ci_col in subset_df.columns and pd.notna(row[ci_col]) else 0.0
                        
                        is_best = False
                        if check_best and prefix in best_values:
                            is_best = np.isclose(m_val, best_values[prefix])
                        
                        main_str = f"{m_val:.3f}"
                        if is_best:
                            cell_text = f"$\\mathbf{{{main_str}}}_{{{{\\pm {c_val:.3f}}}}}$"
                        else:
                            cell_text = f"${main_str}_{{{{\\pm {c_val:.3f}}}}}$"
                            
                        row_data.append(cell_text)
                    else:
                        row_data.append("-")
                
                f.write(" & ".join(row_data) + " \\\\\n")

        # 3. Write Main Models
        write_rows(df_main, check_best=True)
        
        # 4. Write Ensemble Models (Separated by \hline, no bolding)
        if not df_ens.empty:
            f.write("\\hline\n")
            write_rows(df_ens, check_best=False) 
            
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        
    print(f"✅ Full LaTeX tabular generated: {output_name}")

if __name__ == "__main__":
    try:
        df = pd.read_csv("aggregated_model_results.csv")
        
        metrics_dict = {
            "fg_mean_f1": "$F_1^{(m)}$",
            "f1_critical": "$F_1^{(ci)}$",
            "f1_high": "$F_1^{(hi)}$",
            "f1_low": "$F_1^{(li)}$",
            "diameter_error": "$DE$",
            "cldice": "$clDice$",
            "auc_uq": "$\\mathcal{C}$", # Fixed string escaping for \mathcal
            "fg_mean_hd95": "$HD_{95}$"
        }
        
        generate_full_latex_tabular(df, metrics_dict, "results_table.tex")
    except FileNotFoundError:
        print("Error: aggregated_model_results.csv not found.")