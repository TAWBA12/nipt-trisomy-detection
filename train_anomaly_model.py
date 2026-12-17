import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Define file paths
CONTROL_FILE = 'WBJPE18018554.chrAll.NP.tsv'
PATIENT_FILE = 'patient_trisomique.txt'

def load_data(filepath, file_type='tsv'):
    """Loads and cleans data."""
    if file_type == 'tsv':
        df = pd.read_csv(filepath, sep=r'\s+', on_bad_lines='skip')
    else:
        # Flexible reading for patient file
        try:
             df = pd.read_csv(filepath, sep=',')
        except:
             df = pd.read_csv(filepath, sep=None, engine='python', on_bad_lines='skip')

    # Normalize Chromosome column
    if 'Chrom' in df.columns:
        df['Chrom'] = df['Chrom'].astype(str).str.replace('chr', '')
        
    # Coerce numeric
    cols_to_numeric = ['NP_start', 'NP_end', 'NP_length', 'WPS_median']
    for col in cols_to_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df = df.dropna(subset=['WPS_median', 'NP_length'])
    return df

def train_and_detect():
    print("Loading datasets...")
    df_control = load_data(CONTROL_FILE, 'tsv')
    df_patient = load_data(PATIENT_FILE, 'csv')
    
    if df_control.empty or df_patient.empty:
        print("Error: One of the datasets is empty.")
        return

    print(f"Control samples: {len(df_control)}")
    print(f"Patient samples: {len(df_patient)}")

    # Features for the model
    # We want to predict WPS_median based on structural features like NP_length
    # Note: NP_start/end are positional, might not be generalizable directly unless we bin them, 
    # but NP_length is a good physical feature. 
    # We can also use Chromosome if we One-Hot encode it, but we want the model to learn 
    # 'normal' behavior across the genome. 
    # Actually, if we include Chromosome as a feature, the model might learn "Chr 21 usually has X WPS".
    # But if Trisomy changes that relationship, the model trained on Control will predict "Normal X", 
    # and the Patient will show "Abnormal Y". So using Chromosome is fine.
    
    features = ['NP_length', 'NP_start'] # Simple features
    target = 'WPS_median'
    
    # Encode Chromosome? 
    # Let's keep it simple first. NP_length and local context.
    
    X_train = df_control[features]
    y_train = df_control[target]
    
    X_test = df_patient[features]
    y_test_actual = df_patient[target]

    # Train Model
    print("Training Gradient Boosting Regressor on Control data...")
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate on Train to ensure it learned something
    y_train_pred = model.predict(X_train)
    mse_train = mean_squared_error(y_train, y_train_pred)
    r2_train = r2_score(y_train, y_train_pred)
    print(f"Training MSE: {mse_train:.4f}")
    print(f"Training R² Score: {r2_train:.4f}")
    
    # Save model
    model_path = 'trisomy_detection_model.joblib'
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")

    # Predict on Patient Data
    print("Predicting on Patient data...")
    y_test_pred = model.predict(X_test)
    
    # Calculate Residuals (Actual - Predicted)
    # If Patient has trisomy, WPS might be higher/lower than expected 'normal'
    residuals = y_test_actual - y_test_pred
    
    df_patient['Predicted_WPS'] = y_test_pred
    df_patient['Residual'] = residuals
    
    # Analyze Residuals per Chromosome
    print("\n--- Anomaly Detection Results (Z-Score of Residuals per Chromosome) ---")
    results = []
    
    # Calculate global std of residuals on control to standardize?
    # Or just self-standardize? Let's use control residual std as baseline if possible, 
    # but we only processed patient residuals here.
    # Let's standardize by the patient's own variation to find the OUTLIER chromosome.
    
    for chrom, group in df_patient.groupby('Chrom'):
        mean_res = group['Residual'].mean()
        std_res = group['Residual'].std()
        count = len(group)
        results.append({
            'Chromosome': chrom,
            'Mean_Residual': mean_res,
            'Std_Residual': std_res,
            'Count': count
        })
        
    res_df = pd.DataFrame(results)
    
    # Calculate Z-score of the Mean Residuals across chromosomes
    # We want to see which chromosome deviates from the others
    global_mean_of_means = res_df['Mean_Residual'].mean()
    global_std_of_means = res_df['Mean_Residual'].std()
    
    res_df['Anomaly_Score_Z'] = (res_df['Mean_Residual'] - global_mean_of_means) / global_std_of_means
    
    # Sort by Anomaly Score
    try:
        res_df['Chromosome_Int'] = pd.to_numeric(res_df['Chromosome'], errors='coerce')
        res_df = res_df.sort_values('Chromosome_Int').drop(columns=['Chromosome_Int'])
    except:
        res_df = res_df.sort_values('Chromosome')

    print(res_df[['Chromosome', 'Mean_Residual', 'Anomaly_Score_Z']].to_string(index=False))
    
    # Highlight anomalies
    anomalies = res_df[res_df['Anomaly_Score_Z'].abs() > 2.0]
    if not anomalies.empty:
        print("\n[!] DETECTED ANOMALIES:")
        print(anomalies)
    else:
        print("\nNo significant anomalies detected (Threshold Z > 2.0).")

    # Plot
    plt.figure(figsize=(14, 7))
    sns.barplot(x='Chromosome', y='Anomaly_Score_Z', data=res_df, palette='viridis')
    plt.axhline(2.0, color='r', linestyle='--', label='Threshold (+2.0)')
    plt.axhline(-2.0, color='r', linestyle='--', label='Threshold (-2.0)')
    plt.title('Chromosome Anomaly Scores (Z-score of Residuals)')
    plt.ylabel('Anomaly Score (Z)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('trisomy_detection_scores.png')
    print("Saved plot to trisomy_detection_scores.png")

if __name__ == "__main__":
    train_and_detect()
