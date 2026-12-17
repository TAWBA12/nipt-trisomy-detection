
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Define file paths
CONTROL_FILE = 'WBJPE18018554.chrAll.NP.tsv'
PATIENT_FILE = 'patient_trisomique.txt'

def load_and_clean_data(filepath, file_type='tsv'):
    """Loads data and normalizes chromosome column"""
    if file_type == 'tsv':
        # Use regex for separator to handle multiple spaces/tabs
        df = pd.read_csv(filepath, sep=r'\s+', on_bad_lines='skip')
    else:
        # Try comma first, if fails try flexible
        try:
             df = pd.read_csv(filepath, sep=',')
        except:
             print(f"Warning: Failed to read {filepath} with comma, trying detected separator.")
             df = pd.read_csv(filepath, sep=None, engine='python', on_bad_lines='skip')
    
    # Ensure Chrom is string
    if 'Chrom' in df.columns:
        df['Chrom'] = df['Chrom'].astype(str).str.replace('chr', '')
    
    # Coerce WPS_median to numeric
    if 'WPS_median' in df.columns:
        df['WPS_median'] = pd.to_numeric(df['WPS_median'], errors='coerce')
    
    df = df.dropna(subset=['WPS_median'])
    
    return df

def analyze_data():
    print("Loading data...")
    if not os.path.exists(CONTROL_FILE) or not os.path.exists(PATIENT_FILE):
        print(f"Error: Files not found. Ensure {CONTROL_FILE} and {PATIENT_FILE} are in the current directory.")
        return

    df_control = load_and_clean_data(CONTROL_FILE, 'tsv')
    df_patient = load_and_clean_data(PATIENT_FILE, 'csv') # It looked like CSV in the view_file output

    print(f"Control data shape: {df_control.shape}")
    print(f"Patient data shape: {df_patient.shape}")

    # Add a type column
    df_control['Type'] = 'Control'
    df_patient['Type'] = 'Patient'

    # Combine for global comparison
    # We focus on relevant columns: Chrom, WPS_median
    common_cols = ['Chrom', 'WPS_median', 'Type']
    df_combined = pd.concat([df_control[common_cols], df_patient[common_cols]])

    # 1. Statistical Summary by Chromosome
    print("\n--- Mean WPS_median per Chromosome (Head) ---")
    stats_control = df_control.groupby('Chrom')['WPS_median'].mean()
    stats_patient = df_patient.groupby('Chrom')['WPS_median'].mean()
    
    comparison = pd.DataFrame({'Control_Mean': stats_control, 'Patient_Mean': stats_patient})
    comparison['Difference'] = comparison['Patient_Mean'] - comparison['Control_Mean']
    
    # Sort by numeric chromosome if possible for display
    try:
        comparison.index = comparison.index.astype(int)
        comparison = comparison.sort_index()
    except:
        pass # Keep as is if X/Y present
        
    print(comparison)

    # 2. Visualization
    plt.figure(figsize=(15, 6))
    sns.boxplot(x='Chrom', y='WPS_median', hue='Type', data=df_combined, palette="Set2")
    plt.title('Distribution of WPS_median per Chromosome: Control vs Patient')
    plt.xlabel('Chromosome')
    plt.ylabel('WPS_median')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('wps_comparison_boxplot.png')
    print("\nSaved boxplot to wps_comparison_boxplot.png")

    # Zoom in on Chromosome 21
    df_21 = df_combined[df_combined['Chrom'] == '21']
    if not df_21.empty:
        plt.figure(figsize=(8, 6))
        sns.violinplot(x='Type', y='WPS_median', data=df_21, palette="Set1")
        plt.title('WPS_median Distribution on Chromosome 21')
        plt.savefig('chr21_violinplot.png')
        print("Saved violin plot to chr21_violinplot.png")
    
if __name__ == "__main__":
    analyze_data()
