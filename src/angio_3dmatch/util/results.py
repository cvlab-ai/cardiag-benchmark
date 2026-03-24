import pandas as pd
from pathlib import Path

def aggregate(root_dir, output_file):
    root_path = Path(root_dir)
    all_summaries = []
    for exp_dir in root_path.iterdir():
        if not exp_dir.is_dir():
            continue
        metrics_path = exp_dir / "metrics.csv"
        if metrics_path.exists():
            print(f"Processing: {exp_dir.name}")
            df = pd.read_csv(metrics_path)
            df_clean = df.groupby('epoch').first().reset_index()
            summary = {"experiment": exp_dir.name}
            for col in df_clean.columns:
                if col in ['step', 'epoch']: continue
                if 'loss' in col.lower():
                    summary[col] = df_clean[col].min()
                else:
                    summary[col] = df_clean[col].max()
            all_summaries.append(summary)
    
    summary_df = pd.DataFrame(all_summaries)
    cols = ['experiment'] + [c for c in summary_df.columns if c != 'experiment']
    summary_df = summary_df[cols]
    summary_df.to_csv(output_file, index=False)
    return summary_df
