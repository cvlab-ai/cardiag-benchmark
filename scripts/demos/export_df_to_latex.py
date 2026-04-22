import pandas as pd
import numpy as np

def generate_full_latex_tabular(df, metrics_to_include, output_name="results_table.tex"):
    # 1. Identify which metrics should be MINIMIZED (Errors) vs MAXIMIZED (Accuracy)
    # Lower is better for HD95 and Diameter Error
    min_is_best = ["fg_mean_hd95", "diameter_error"] 

    # 2. Pre-calculate the "Best" values for each column to highlight them
    best_values = {}
    for prefix in metrics_to_include.keys():
        mean_col = f"{prefix}_mean"
        if mean_col in df.columns:
            if prefix in min_is_best:
                best_values[prefix] = df[mean_col].min()
            else:
                best_values[prefix] = df[mean_col].max()

    num_cols = 1 + len(metrics_to_include) # Model + Metrics
    alignment = "l" + "r" * (num_cols - 1)
    
    with open(output_name, 'w', encoding='utf-8') as f:
        f.write(f"\\begin{{tabular}}{{{alignment}}}\n")
        f.write("\\hline\n")
        
        # Header Row
        headers = ["Model"] + list(metrics_to_include.values())
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df.iterrows():
            row_data = []
            
            # --- Model Name Cleaning ---
            model_name = str(row['task']).replace("semantic_seg_cardiag (baseline_", "").replace(")-best", "").replace("_", " ")
            model_name = model_name.replace("_", "\\_").title() 
            row_data.append(model_name)
     
            # --- Metric Processing ---
            for prefix in metrics_to_include.keys():
                mean_col = f"{prefix}_mean"
                ci_col = f"{prefix}_ci95"
                
                if mean_col in df.columns and pd.notna(row[mean_col]):
                    m_val = row[mean_col]
                    c_val = row[ci_col]
                    
                    # Rounding to 3 decimals for comparison and display
                    is_best = np.isclose(m_val, best_values[prefix])
                    
                    # Format the mean and CI
                    # We use \mathbf for the best values
                    main_str = f"{m_val:.3f}"
                    if is_best:
                        # Wrap in \mathbf for LaTeX bold math
                        cell_text = f"$\\mathbf{{{main_str}}}_{{{{\\pm {c_val:.3f}}}}}$"
                    else:
                        cell_text = f"${main_str}_{{{{\\pm {c_val:.3f}}}}}$"
                        
                    row_data.append(cell_text)
                else:
                    row_data.append("-")
            
            f.write(" & ".join(row_data) + " \\\\\n")
            
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        
    print(f"✅ Full LaTeX tabular with highlights generated: {output_name}")

if __name__ == "__main__":
    # Ensure your CSV is in the same directory
    try:
        df = pd.read_csv("master_aggregate_results.csv")
        
        metrics_dict = {
            "fg_mean_f1": "$F_1^{(m)}$",
            "f1_critical": "$F_1^{(ci)}$",
            "f1_high": "$F_1^{(hi)}$",
            "f1_low": "$F_1^{(li)}$",
            "diameter_error": "$DE$",
            "cldice": "$clDice$",
            "auc_uq": "$\mathcal{C}$", 
            "fg_mean_hd95": "$HD_{95}$"
        }
        
        generate_full_latex_tabular(df, metrics_dict, "results_table.tex")
    except FileNotFoundError:
        print("Error: master_aggregate_results.csv not found.")