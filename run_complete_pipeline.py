#!/usr/bin/env python3
"""
Complete Parkinson's Disease Detection Pipeline
==============================================

This script runs the complete pipeline from feature extraction to model evaluation.

Steps:
1. Extract features from spiral drawing data
2. Preprocess voice data and train baseline models
3. Comprehensive model training and evaluation
4. Generate reports and visualizations
"""

import subprocess
import sys
import os
import time

def run_script(script_name, description):
    """Run a Python script and handle any errors."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"Running: {script_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, check=True)
        print(result.stdout)
        elapsed_time = time.time() - start_time
        print(f"[+] Completed successfully in {elapsed_time:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error running {script_name}:")
        print(f"Error code: {e.returncode}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    """Run the complete pipeline."""
    print("Parkinson's Disease Detection - Complete Pipeline")
    print("=" * 60)
    
    # Check if required directories exist
    required_dirs = ['data', 'reports']
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
            print(f"[+] Created directory: {dir_name}")
    
    # Step 1: Extract spiral features
    if not run_script("first.py", "Spiral Feature Extraction"):
        print("[ERROR] Pipeline failed at spiral feature extraction")
        return False
    
    # Step 2: Voice preprocessing and baseline models
    if not run_script("voice_preprocessing.py", "Voice Preprocessing & Baseline Models"):
        print("[ERROR] Pipeline failed at voice preprocessing")
        return False
    
    # Step 3: Comprehensive model training and evaluation
    if not run_script("model_training.py", "Comprehensive Model Training & Evaluation"):
        print("[ERROR] Pipeline failed at model training")
        return False
    
    # Step 4: Combined multi-modal model
    if not run_script("combined_model.py", "Multi-Modal Combined Model"):
        print("[ERROR] Pipeline failed at combined model training")
        return False
    
    # Final summary
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("Generated files:")
    print("Data files:")
    print("   - data/parkinsons_spiral/dynamic_spiral_features.csv")
    print("   - data/parkinsons_voice/processed_voice_features.csv")
    print("\nReports:")
    print("   - reports/baseline_model_results.csv")
    print("   - reports/model_comparison_results.csv")
    print("   - reports/spiral_feature_importance.csv")
    print("   - reports/voice_feature_importance.csv")
    print("   - reports/best_models_summary.csv")
    print("   - reports/combined_model_comparison.csv")
    print("   - reports/combined_feature_importance.csv")
    print("   - reports/combined_model_info.csv")
    print("\nVisualizations:")
    print("   - reports/baseline_model_analysis.png")
    print("   - reports/comprehensive_model_analysis.png")
    print("   - reports/combined_model_analysis.png")
    print("\nModels:")
    print("   - models/combined_parkinsons_model.pkl")
    print("   - models/combined_parkinsons_scaler.pkl")
    print(f"\n{'='*60}")
    print("Next steps:")
    print("1. Review the generated reports in the 'reports/' directory")
    print("2. Analyze the visualizations for insights")
    print("3. Consider hyperparameter tuning for better performance")
    print("4. Explore ensemble methods combining both datasets")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
