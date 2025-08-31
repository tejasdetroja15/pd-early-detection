#!/usr/bin/env python3
"""
Parkinson's Disease Prediction Script
====================================

This script loads the trained combined model and makes predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_model_and_scaler():
    """Load the trained model and scaler."""
    try:
        model = joblib.load('models/combined_parkinsons_model.pkl')
        scaler = joblib.load('models/combined_parkinsons_scaler.pkl')
        print("[+] Model and scaler loaded successfully")
        return model, scaler
    except FileNotFoundError:
        print("[ERROR] Model files not found. Please run the training pipeline first.")
        return None, None

def predict_parkinsons(spiral_features, voice_features, model, scaler):
    """
    Make prediction using combined spiral and voice features.
    
    Parameters:
    spiral_features: dict with keys ['x_mean', 'y_mean', 'x_std', 'y_std', 'path_length', 
                                   'vel_mean', 'vel_std', 'pres_mean', 'pres_std', 'pen_lifts']
    voice_features: dict with voice feature values (22 features)
    model: trained model
    scaler: fitted scaler
    
    Returns:
    prediction: 0 (healthy) or 1 (Parkinson's)
    probability: confidence score
    """
    
    # Expected spiral features
    expected_spiral = ['x_mean', 'y_mean', 'x_std', 'y_std', 'path_length', 
                      'vel_mean', 'vel_std', 'pres_mean', 'pres_std', 'pen_lifts']
    
    # Expected voice features (from the dataset)
    expected_voice = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 
                     'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 
                     'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 
                     'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 
                     'spread1', 'spread2', 'D2', 'PPE']
    
    # Validate input features
    missing_spiral = [f for f in expected_spiral if f not in spiral_features]
    missing_voice = [f for f in expected_voice if f not in voice_features]
    
    if missing_spiral:
        print(f"[ERROR] Missing spiral features: {missing_spiral}")
        return None, None
    
    if missing_voice:
        print(f"[ERROR] Missing voice features: {missing_voice}")
        return None, None
    
    # Create feature vector
    spiral_values = [spiral_features[f] for f in expected_spiral]
    voice_values = [voice_features[f] for f in expected_voice]
    
    # Combine features
    combined_features = spiral_values + voice_values
    
    # Convert to numpy array and reshape
    X = np.array(combined_features).reshape(1, -1)
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Make prediction
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]  # Probability of Parkinson's
    
    return prediction, probability

def example_prediction():
    """Example of how to use the prediction function."""
    print("=== Example Prediction ===")
    
    # Load model
    model, scaler = load_model_and_scaler()
    if model is None:
        return
    
    # Example spiral features (you would get these from actual spiral drawing)
    spiral_features = {
        'x_mean': 150.0,
        'y_mean': 200.0,
        'x_std': 50.0,
        'y_std': 60.0,
        'path_length': 3000.0,
        'vel_mean': 0.5,
        'vel_std': 1.2,
        'pres_mean': 1500.0,
        'pres_std': 200.0,
        'pen_lifts': 2.0
    }
    
    # Example voice features (you would get these from voice analysis)
    voice_features = {
        'MDVP:Fo(Hz)': 120.0,
        'MDVP:Fhi(Hz)': 140.0,
        'MDVP:Flo(Hz)': 100.0,
        'MDVP:Jitter(%)': 0.005,
        'MDVP:Jitter(Abs)': 0.00005,
        'MDVP:RAP': 0.002,
        'MDVP:PPQ': 0.003,
        'Jitter:DDP': 0.006,
        'MDVP:Shimmer': 0.02,
        'MDVP:Shimmer(dB)': 0.15,
        'Shimmer:APQ3': 0.01,
        'Shimmer:APQ5': 0.012,
        'MDVP:APQ': 0.015,
        'Shimmer:DDA': 0.03,
        'NHR': 0.01,
        'HNR': 25.0,
        'RPDE': 0.4,
        'DFA': 0.7,
        'spread1': -5.0,
        'spread2': 0.2,
        'D2': 2.5,
        'PPE': 0.2
    }
    
    # Make prediction
    prediction, probability = predict_parkinsons(spiral_features, voice_features, model, scaler)
    
    if prediction is not None:
        result = "Parkinson's Disease" if prediction == 1 else "Healthy"
        confidence = probability if prediction == 1 else (1 - probability)
        
        print(f"\nPrediction Result:")
        print(f"Diagnosis: {result}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Raw probability: {probability:.4f}")
        
        if prediction == 1:
            print(f"\n[WARNING] High probability of Parkinson's disease detected.")
            print(f"Recommendation: Consult a healthcare professional for further evaluation.")
        else:
            print(f"\n[INFO] Low probability of Parkinson's disease.")
            print(f"Recommendation: Continue regular health monitoring.")

def batch_predict_from_csv(csv_file):
    """Make predictions for multiple samples from a CSV file."""
    print(f"=== Batch Prediction from {csv_file} ===")
    
    # Load model
    model, scaler = load_model_and_scaler()
    if model is None:
        return
    
    try:
        # Load data
        data = pd.read_csv(csv_file)
        print(f"Loaded {len(data)} samples from {csv_file}")
        
        # Make predictions
        predictions = []
        probabilities = []
        
        for idx, row in data.iterrows():
            # Extract spiral and voice features
            spiral_features = {
                'x_mean': row['x_mean'],
                'y_mean': row['y_mean'],
                'x_std': row['x_std'],
                'y_std': row['y_std'],
                'path_length': row['path_length'],
                'vel_mean': row['vel_mean'],
                'vel_std': row['vel_std'],
                'pres_mean': row['pres_mean'],
                'pres_std': row['pres_std'],
                'pen_lifts': row['pen_lifts']
            }
            
            # Extract voice features (assuming they're in the CSV)
            voice_features = {}
            voice_columns = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 
                           'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 
                           'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 
                           'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 
                           'spread1', 'spread2', 'D2', 'PPE']
            
            for col in voice_columns:
                if col in row:
                    voice_features[col] = row[col]
                else:
                    print(f"[WARNING] Missing voice feature: {col}")
                    voice_features[col] = 0.0  # Default value
            
            # Make prediction
            pred, prob = predict_parkinsons(spiral_features, voice_features, model, scaler)
            
            if pred is not None:
                predictions.append(pred)
                probabilities.append(prob)
            else:
                predictions.append(None)
                probabilities.append(None)
        
        # Add predictions to dataframe
        data['prediction'] = predictions
        data['probability'] = probabilities
        data['diagnosis'] = ['Parkinson\'s' if p == 1 else 'Healthy' if p == 0 else 'Error' for p in predictions]
        
        # Save results
        output_file = csv_file.replace('.csv', '_predictions.csv')
        data.to_csv(output_file, index=False)
        print(f"Predictions saved to {output_file}")
        
        # Summary
        valid_predictions = [p for p in predictions if p is not None]
        if valid_predictions:
            parkinsons_count = sum(valid_predictions)
            healthy_count = len(valid_predictions) - parkinsons_count
            
            print(f"\nPrediction Summary:")
            print(f"Total samples: {len(data)}")
            print(f"Valid predictions: {len(valid_predictions)}")
            print(f"Predicted Healthy: {healthy_count}")
            print(f"Predicted Parkinson's: {parkinsons_count}")
            print(f"Average probability: {np.mean([p for p in probabilities if p is not None]):.3f}")
        
    except FileNotFoundError:
        print(f"[ERROR] File {csv_file} not found")
    except Exception as e:
        print(f"[ERROR] Error processing file: {e}")

if __name__ == "__main__":
    print("Parkinson's Disease Prediction Script")
    print("=" * 50)
    
    # Example prediction
    example_prediction()
    
    print("\n" + "=" * 50)
    print("Usage Examples:")
    print("1. Run example prediction: python predict.py")
    print("2. Batch prediction from CSV: python predict.py --batch your_data.csv")
    print("3. Use in your code:")
    print("   from predict import predict_parkinsons, load_model_and_scaler")
    print("   model, scaler = load_model_and_scaler()")
    print("   prediction, prob = predict_parkinsons(spiral_features, voice_features, model, scaler)")
