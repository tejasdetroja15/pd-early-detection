#!/usr/bin/env python3
"""
Parkinson's Disease Prediction Web Application
=============================================

A simple Flask web app for uploading spiral and voice data files
and getting Parkinson's disease predictions.

Usage:
    python web_app.py
    Then open http://localhost:5000 in your browser
"""

from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import os
import joblib
import pandas as pd
import numpy as np
from werkzeug.utils import secure_filename
from predict_new_data import extract_spiral_features, extract_voice_features, predict_parkinsons

app = Flask(__name__)
app.secret_key = 'parkinsons_prediction_secret_key'

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt', 'csv'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the trained model and scaler."""
    try:
        model = joblib.load('models/combined_parkinsons_model.pkl')
        scaler = joblib.load('models/combined_parkinsons_scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        return None, None

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request."""
    try:
        # Check if model is available
        model, scaler = load_model()
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not found. Please run the training pipeline first.'
            })
        
        # Get uploaded files
        spiral_file = request.files.get('spiral_file')
        voice_file = request.files.get('voice_file')
        
        if not spiral_file and not voice_file:
            return jsonify({
                'success': False,
                'error': 'Please upload at least one file (spiral or voice).'
            })
        
        spiral_path = None
        voice_path = None
        
        # Save spiral file
        if spiral_file and spiral_file.filename:
            if not allowed_file(spiral_file.filename):
                return jsonify({
                    'success': False,
                    'error': 'Invalid spiral file format. Please upload a .txt file.'
                })
            
            spiral_filename = secure_filename(spiral_file.filename)
            spiral_path = os.path.join(app.config['UPLOAD_FOLDER'], spiral_filename)
            spiral_file.save(spiral_path)
        
        # Save voice file
        if voice_file and voice_file.filename:
            if not allowed_file(voice_file.filename):
                return jsonify({
                    'success': False,
                    'error': 'Invalid voice file format. Please upload a .csv file.'
                })
            
            voice_filename = secure_filename(voice_file.filename)
            voice_path = os.path.join(app.config['UPLOAD_FOLDER'], voice_filename)
            voice_file.save(voice_path)
        
        # Make prediction
        prediction, probability = predict_parkinsons(spiral_path, voice_path, model, scaler)
        
        # Clean up uploaded files
        if spiral_path and os.path.exists(spiral_path):
            os.remove(spiral_path)
        if voice_path and os.path.exists(voice_path):
            os.remove(voice_path)
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Failed to make prediction. Please check your file formats.'
            })
        
        # Format result
        result = "Parkinson's Disease" if prediction == 1 else "Healthy/Control"
        confidence = probability if prediction == 1 else (1 - probability)
        
        return jsonify({
            'success': True,
            'prediction': result,
            'confidence': f"{confidence:.2%}",
            'probability': f"{probability:.4f}",
            'raw_prediction': int(prediction),
            'raw_probability': float(probability)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'An error occurred: {str(e)}'
        })

@app.route('/health')
def health():
    """Health check endpoint."""
    model, scaler = load_model()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

if __name__ == '__main__':
    print("Starting Parkinson's Disease Prediction Web App...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)
