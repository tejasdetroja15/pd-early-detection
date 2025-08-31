#!/usr/bin/env python3
"""
Parkinson's Disease Prediction for New Data
==========================================

This script takes new spiral and voice data files as input,
extracts features automatically, and predicts Parkinson's disease.

Usage:
    python predict_new_data.py
    python predict_new_data.py --spiral path/to/spiral.txt --voice path/to/voice.csv
"""

import joblib
import pandas as pd
import numpy as np
import os
import argparse
import sys
from pathlib import Path

def load_model_and_scaler():
    """Load the trained model and scaler."""
    try:
        model = joblib.load('models/combined_parkinsons_model.pkl')
        scaler = joblib.load('models/combined_parkinsons_scaler.pkl')
        print("[+] Model and scaler loaded successfully")
        return model, scaler
    except FileNotFoundError:
        print("[ERROR] Model files not found. Please run the training pipeline first.")
        print("Expected files:")
        print("  - models/combined_parkinsons_model.pkl")
        print("  - models/combined_parkinsons_scaler.pkl")
        return None, None

def extract_spiral_features(file_path):
    """
    Extract spiral features from a TXT file.
    
    Expected format: x;y;timestamp;button_status;azimuth;altitude;pressure
    """
    try:
        print(f"[+] Extracting spiral features from: {file_path}")
        
        # Load data
        data = np.loadtxt(file_path, delimiter=';')
        
        if data.shape[1] < 7:
            print(f"[ERROR] Expected 7 columns, got {data.shape[1]}")
            return None
        
        # Extract coordinates and pressure
        x = data[:, 0]
        y = data[:, 1]
        pressure = data[:, 5]  # pressure column
        
        # Calculate velocity
        dx = np.diff(x)
        dy = np.diff(y)
        velocity = np.sqrt(dx**2 + dy**2)
        
        # Calculate path length
        path_length = np.sum(np.sqrt(dx**2 + dy**2))
        
        # Count pen lifts (when pressure is 0)
        pen_lifts = np.sum(pressure == 0)
        
        # Extract features
        features = {
            'x_mean': float(np.mean(x)),
            'y_mean': float(np.mean(y)),
            'x_std': float(np.std(x)),
            'y_std': float(np.std(y)),
            'path_length': float(path_length),
            'vel_mean': float(np.mean(velocity)),
            'vel_std': float(np.std(velocity)),
            'pres_mean': float(np.mean(pressure)),
            'pres_std': float(np.std(pressure)),
            'pen_lifts': int(pen_lifts)
        }
        
        print(f"[+] Extracted {len(features)} spiral features")
        return features
        
    except Exception as e:
        print(f"[ERROR] Failed to extract spiral features: {e}")
        return None

def extract_voice_features(file_path):
    """
    Extract voice features from a CSV file.
    
    Expected format: CSV with voice feature columns
    """
    try:
        print(f"[+] Extracting voice features from: {file_path}")
        
        # Load data
        df = pd.read_csv(file_path)
        
        # Expected voice features
        expected_features = [
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)',
            'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
            'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
            'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA',
            'spread1', 'spread2', 'D2', 'PPE'
        ]
        
        # Check if all expected features are present
        missing_features = [f for f in expected_features if f not in df.columns]
        if missing_features:
            print(f"[WARNING] Missing voice features: {missing_features}")
            print(f"[WARNING] Available features: {list(df.columns)}")
            return None
        
        # If multiple rows, take the first one
        if df.shape[0] > 1:
            print(f"[WARNING] Multiple rows found, using first row")
            df = df.iloc[0:1]
        
        # Extract features
        features = {}
        for feature in expected_features:
            features[feature] = float(df[feature].iloc[0])
        
        print(f"[+] Extracted {len(features)} voice features")
        return features
        
    except Exception as e:
        print(f"[ERROR] Failed to extract voice features: {e}")
        return None

def predict_parkinsons(spiral_file=None, voice_file=None, model=None, scaler=None):
    """
    Make Parkinson's disease prediction from spiral and/or voice files.
    
    Parameters:
    spiral_file: Path to spiral drawing TXT file
    voice_file: Path to voice features CSV file
    model: Trained model (if None, will load from file)
    scaler: Trained scaler (if None, will load from file)
    
    Returns:
    prediction: 0 (Healthy) or 1 (Parkinson's)
    probability: Confidence score
    """
    
    # Load model and scaler if not provided
    if model is None or scaler is None:
        model, scaler = load_model_and_scaler()
        if model is None:
            return None, None
    
    # Extract features
    features = {}
    
    if spiral_file and os.path.exists(spiral_file):
        spiral_features = extract_spiral_features(spiral_file)
        if spiral_features:
            features.update(spiral_features)
        else:
            print("[ERROR] Failed to extract spiral features")
            return None, None
    else:
        print("[WARNING] No spiral file provided or file not found")
    
    if voice_file and os.path.exists(voice_file):
        voice_features = extract_voice_features(voice_file)
        if voice_features:
            features.update(voice_features)
        else:
            print("[ERROR] Failed to extract voice features")
            return None, None
    else:
        print("[WARNING] No voice file provided or file not found")
    
    if not features:
        print("[ERROR] No features extracted from either file")
        return None, None
    
    # Convert to DataFrame
    df_features = pd.DataFrame([features])
    
    # Check if all expected features are present
    expected_features = [
        'x_mean', 'y_mean', 'x_std', 'y_std', 'path_length',
        'vel_mean', 'vel_std', 'pres_mean', 'pres_std', 'pen_lifts',
        'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)',
        'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
        'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
        'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA',
        'spread1', 'spread2', 'D2', 'PPE'
    ]
    
    missing_features = [f for f in expected_features if f not in df_features.columns]
    if missing_features:
        print(f"[ERROR] Missing features: {missing_features}")
        print(f"[ERROR] Available features: {list(df_features.columns)}")
        return None, None
    
    # Reorder columns to match training data
    df_features = df_features[expected_features]
    
    # Standardize features
    try:
        scaled_features = scaler.transform(df_features)
        print(f"[+] Features standardized successfully")
    except Exception as e:
        print(f"[ERROR] Failed to standardize features: {e}")
        return None, None
    
    # Make prediction
    try:
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]  # Probability of Parkinson's
        print(f"[+] Prediction completed successfully")
        return prediction, probability
    except Exception as e:
        print(f"[ERROR] Failed to make prediction: {e}")
        return None, None

def interactive_mode():
    """Run in interactive mode, prompting for file paths."""
    print("=== Parkinson's Disease Prediction - Interactive Mode ===")
    print()
    
    # Get file paths
    spiral_path = input("Enter spiral drawing TXT file path (or press Enter to skip): ").strip()
    voice_path = input("Enter voice features CSV file path (or press Enter to skip): ").strip()
    
    # Validate paths
    if not spiral_path and not voice_path:
        print("[ERROR] At least one file (spiral or voice) must be provided")
        return
    
    if spiral_path and not os.path.exists(spiral_path):
        print(f"[ERROR] Spiral file not found: {spiral_path}")
        return
    
    if voice_path and not os.path.exists(voice_path):
        print(f"[ERROR] Voice file not found: {voice_path}")
        return
    
    # Make prediction
    prediction, probability = predict_parkinsons(spiral_path, voice_path)
    
    if prediction is not None:
        print("\n" + "="*50)
        print("PREDICTION RESULT")
        print("="*50)
        
        result = "Parkinson's Disease" if prediction == 1 else "Healthy/Control"
        confidence = probability if prediction == 1 else (1 - probability)
        
        print(f"Diagnosis: {result}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Raw probability: {probability:.4f}")
        
        if prediction == 1:
            print(f"\n[WARNING] High probability of Parkinson's disease detected.")
            print(f"Recommendation: Consult a healthcare professional for further evaluation.")
        else:
            print(f"\n[INFO] Low probability of Parkinson's disease.")
            print(f"Recommendation: Continue regular health monitoring.")
        
        print("="*50)

def batch_mode(input_dir):
    """Process all files in a directory."""
    print(f"=== Batch Processing Directory: {input_dir} ===")
    
    # Find all spiral and voice files
    spiral_files = list(Path(input_dir).glob("*.txt"))
    voice_files = list(Path(input_dir).glob("*.csv"))
    
    print(f"Found {len(spiral_files)} spiral files and {len(voice_files)} voice files")
    
    results = []
    
    # Process each pair
    for spiral_file in spiral_files:
        # Find matching voice file (same name, different extension)
        voice_file = spiral_file.with_suffix('.csv')
        
        if voice_file.exists():
            print(f"\nProcessing: {spiral_file.name}")
            prediction, probability = predict_parkinsons(str(spiral_file), str(voice_file))
            
            if prediction is not None:
                result = {
                    'file': spiral_file.name,
                    'prediction': prediction,
                    'probability': probability,
                    'diagnosis': "Parkinson's" if prediction == 1 else "Healthy"
                }
                results.append(result)
                print(f"  Result: {result['diagnosis']} (Confidence: {probability:.2%})")
            else:
                print(f"  Failed to process {spiral_file.name}")
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = Path(input_dir) / "predictions.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\n[+] Results saved to: {output_file}")
        
        # Summary
        parkinsons_count = sum(1 for r in results if r['prediction'] == 1)
        healthy_count = len(results) - parkinsons_count
        
        print(f"\nSummary:")
        print(f"  Total processed: {len(results)}")
        print(f"  Predicted Healthy: {healthy_count}")
        print(f"  Predicted Parkinson's: {parkinsons_count}")
        print(f"  Average probability: {np.mean([r['probability'] for r in results]):.3f}")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Parkinson's Disease Prediction")
    parser.add_argument('--spiral', help='Path to spiral drawing TXT file')
    parser.add_argument('--voice', help='Path to voice features CSV file')
    parser.add_argument('--batch', help='Process all files in directory')
    parser.add_argument('--example', action='store_true', help='Run with example data')
    
    args = parser.parse_args()
    
    if args.example:
        print("=== Running with Example Data ===")
        # Create example files
        example_spiral = "example_spiral.txt"
        example_voice = "example_voice.csv"
        
        # Create example spiral data
        spiral_data = np.array([
            [100, 100, 0, 1, 0, 0, 1000],
            [110, 110, 100, 1, 0, 0, 1100],
            [120, 120, 200, 1, 0, 0, 1200],
            [130, 130, 300, 1, 0, 0, 1300],
            [140, 140, 400, 1, 0, 0, 1400]
        ])
        np.savetxt(example_spiral, spiral_data, delimiter=';', fmt='%d')
        
        # Create example voice data
        voice_data = pd.DataFrame([{
            'MDVP:Fo(Hz)': 120.0, 'MDVP:Fhi(Hz)': 140.0, 'MDVP:Flo(Hz)': 100.0,
            'MDVP:Jitter(%)': 0.005, 'MDVP:Jitter(Abs)': 0.00005, 'MDVP:RAP': 0.002,
            'MDVP:PPQ': 0.003, 'Jitter:DDP': 0.006, 'MDVP:Shimmer': 0.02,
            'MDVP:Shimmer(dB)': 0.15, 'Shimmer:APQ3': 0.01, 'Shimmer:APQ5': 0.012,
            'MDVP:APQ': 0.015, 'Shimmer:DDA': 0.03, 'NHR': 0.01, 'HNR': 25.0,
            'RPDE': 0.4, 'DFA': 0.7, 'spread1': -5.0, 'spread2': 0.2, 'D2': 2.5, 'PPE': 0.2
        }])
        voice_data.to_csv(example_voice, index=False)
        
        prediction, probability = predict_parkinsons(example_spiral, example_voice)
        
        if prediction is not None:
            result = "Parkinson's Disease" if prediction == 1 else "Healthy/Control"
            print(f"Example prediction: {result} (Probability: {probability:.4f})")
        
        # Clean up
        os.remove(example_spiral)
        os.remove(example_voice)
        
    elif args.batch:
        batch_mode(args.batch)
        
    elif args.spiral or args.voice:
        prediction, probability = predict_parkinsons(args.spiral, args.voice)
        
        if prediction is not None:
            result = "Parkinson's Disease" if prediction == 1 else "Healthy/Control"
            confidence = probability if prediction == 1 else (1 - probability)
            
            print(f"\nPrediction: {result}")
            print(f"Confidence: {confidence:.2%}")
            print(f"Probability: {probability:.4f}")
        else:
            print("Failed to make prediction")
            
    else:
        interactive_mode()

if __name__ == "__main__":
    main()
