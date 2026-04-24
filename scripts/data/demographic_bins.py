import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json

def plot_demographic_histogram(json_path="extra.json", output_name="demographic_histogram.png"):
    print(f"Loading data from {json_path}...")
    
    # 1. Load the master JSON index
    with open(json_path, "r") as f:
        data_index = json.load(f)
        
    # 2. Extract data into a list of dictionaries
    records = []
    for proj_id, meta in data_index.items():
        records.append({
            "age": meta.get("patient_age"),
            "sex": meta.get("patient_sex")
        })
        
    # 3. Create DataFrame and clean data
    df = pd.DataFrame(records)
    df = df.dropna(subset=['age']) # Drop records without age
    
    # Standardize sex column and keep only M/F for a clean comparison
    df['sex'] = df['sex'].astype(str).str.strip().str.upper()
    df = df[df['sex'].isin(['M', 'F'])]
    
    # 4. Create Age Bins
    bins = [0, 50, 65, 80, 120]
    labels = ['<50', '50-65', '65-80', '80+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    
    if df.empty:
        print("No valid data found to plot!")
        return

    # 5. Plotting Setup
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    
    # Create the grouped bar chart (histogram of categorical/binned data)
    ax = sns.countplot(
        data=df, 
        x='age_group', 
        hue='sex', 
        palette={'M': '#3498db', 'F': '#e74c3c'},
        edgecolor='black',
        linewidth=1,
        alpha=0.85
    )
    
    # 6. Formatting and Labels
    plt.title("Patient Demographics", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Age Group (Years)", fontsize=13, fontweight='bold')
    plt.ylabel("Number of Patients", fontsize=13, fontweight='bold')
    
    plt.legend(title='Patient Sex', title_fontsize='12', fontsize='11', loc='upper right', shadow=True)
    
    # Add count numbers on top of the bars
    for p in ax.patches:
        height = p.get_height()
        if pd.notna(height) and height > 0:
            ax.annotate(f'{int(height)}', 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='bottom', 
                        fontsize=11, color='black', 
                        xytext=(0, 3), 
                        textcoords='offset points')

    sns.despine()
    plt.tight_layout()
    
    # 7. Save and Show
    plt.savefig(output_name, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Success! Histogram saved as {output_name}")
    plt.show()

if __name__ == "__main__":
    plot_demographic_histogram(
        json_path="extra.json", 
        output_name="demographics_distribution.png"
    )