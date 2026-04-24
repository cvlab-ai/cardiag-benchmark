import os
import glob
import pandas as pd
import numpy as np
import scipy.stats

def compute_mean_ci(data):
    data = data.dropna()
    n = len(data)
    if n == 0:
        return np.nan, np.nan
        
    mean = np.mean(data)
    se = scipy.stats.sem(data)
    
    if se == 0 or n < 2:
        return mean, 0.0
        
    h = se * scipy.stats.t.ppf((1 + 0.95) / 2., n-1)
    return mean, h

def main():
    csv_files = glob.glob('results_semantic_seg_cardiag (*)-best.csv')
    
    if not csv_files:
        print("No CSV files found matching the pattern.")
        return
    
    csv_files += ['results_x entropy_weighted.csv', 'results_x soft_voting.csv', 'results_x hard_voting.csv' ]

    metrics = [
        'fg_mean_f1', 
        'f1_critical', 
        'f1_high', 
        'f1_low', 
        'class_26_f1', 
        'fg_mean_dice', 
        'fg_mean_hd95', 
        'diameter_error', 
        'cldice', 
        'auc_uq'
    ]
    
    aggregated_results = []

    for file in csv_files:
        try:
            df = pd.read_csv(file)
            
            task_name = df['task'].iloc[0] if 'task' in df.columns else os.path.basename(file)
            gflops = df['gflops'].iloc[0] if 'gflops' in df.columns else np.nan
            params_m = df['params_M'].iloc[0] if 'params_M' in df.columns else np.nan
            
            row_data = {
                'task': task_name,
                'gflops': gflops,
                'params_M': params_m
            }
            
            for metric in metrics:
                mean_key = f'{metric}_mean'
                ci_key = f'{metric}_ci95'
                
                if metric in df.columns:
                    mean_val, ci_val = compute_mean_ci(df[metric])
                    row_data[mean_key] = mean_val
                    row_data[ci_key] = ci_val
                else:
                    row_data[mean_key] = np.nan
                    row_data[ci_key] = np.nan
            
            aggregated_results.append(row_data)
            print(f"Processed: {file}")
            
        except Exception as e:
            print(f"Error processing {file}: {e}")

    summary_df = pd.DataFrame(aggregated_results)
    
    if 'fg_mean_f1_mean' in summary_df.columns:
        summary_df = summary_df.sort_values(by='fg_mean_f1_mean', ascending=False)
    
    output_filename = 'aggregated_model_results.csv'
    summary_df.to_csv(output_filename, index=False)
    print(f"\nAggregation complete! Saved to {output_filename}")

if __name__ == "__main__":
    main()
