# Parkinson's Disease Prediction System - Usage Guide

## 🎯 Overview

This system provides multiple ways to predict Parkinson's disease using spiral drawing and voice data:

1. **Command-line script** (`predict_new_data.py`)
2. **Web application** (`web_app.py`)
3. **Python functions** (`predict.py`)

## 🚀 Quick Start

### Prerequisites

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the complete training pipeline:**
   ```bash
   python run_complete_pipeline.py
   ```

3. **Verify model files exist:**
   - `models/combined_parkinsons_model.pkl`
   - `models/combined_parkinsons_scaler.pkl`

## 📁 File Format Requirements

### Spiral Drawing Data (.txt)
- **Format:** 7 columns separated by semicolons
- **Columns:** `x;y;timestamp;button_status;azimuth;altitude;pressure`
- **Example:**
  ```
  100;150;0;1;0;0;1000
  110;160;100;1;0;0;1100
  120;170;200;1;0;0;1200
  ```

### Voice Features Data (.csv)
- **Format:** CSV with 22 voice features
- **Required columns:**
  - `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)`
  - `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`
  - `MDVP:PPQ`, `Jitter:DDP`, `MDVP:Shimmer`
  - `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`
  - `MDVP:APQ`, `Shimmer:DDA`, `NHR`, `HNR`
  - `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE`

## 🔧 Usage Methods

### 1. Command-Line Script (`predict_new_data.py`)

#### Interactive Mode
```bash
python predict_new_data.py
```
- Prompts for file paths
- Supports both spiral and voice files
- Provides detailed results

#### Command-Line Arguments
```bash
# Single file prediction
python predict_new_data.py --spiral path/to/spiral.txt
python predict_new_data.py --voice path/to/voice.csv

# Both files
python predict_new_data.py --spiral path/to/spiral.txt --voice path/to/voice.csv

# Batch processing
python predict_new_data.py --batch path/to/directory

# Example with test data
python predict_new_data.py --example
```

#### Batch Processing
- Place spiral files (`.txt`) and voice files (`.csv`) in a directory
- Files should have matching names (e.g., `patient1.txt` and `patient1.csv`)
- Results saved to `predictions.csv`

### 2. Web Application (`web_app.py`)

#### Start the Web Server
```bash
python web_app.py
```

#### Access the Interface
1. Open browser: `http://localhost:5000`
2. Upload spiral and/or voice files
3. Click "Analyze & Predict"
4. View results instantly

#### Features
- Drag-and-drop file upload
- Real-time prediction
- Beautiful UI with results display
- File format validation
- Error handling

### 3. Python Functions (`predict.py`)

#### Import and Use
```python
from predict import predict_parkinsons, load_model_and_scaler

# Load model
model, scaler = load_model_and_scaler()

# Prepare features
spiral_features = {
    'x_mean': 150.0, 'y_mean': 200.0, 'x_std': 50.0,
    'y_std': 60.0, 'path_length': 3000.0, 'vel_mean': 0.5,
    'vel_std': 1.2, 'pres_mean': 1500.0, 'pres_std': 200.0,
    'pen_lifts': 2.0
}

voice_features = {
    'MDVP:Fo(Hz)': 120.0, 'MDVP:Fhi(Hz)': 140.0,
    # ... (all 22 voice features)
}

# Make prediction
prediction, probability = predict_parkinsons(
    spiral_features, voice_features, model, scaler
)

print(f"Prediction: {'Parkinson\'s' if prediction == 1 else 'Healthy'}")
print(f"Confidence: {probability:.2%}")
```

## 📊 Understanding Results

### Prediction Values
- **0:** Healthy/Control
- **1:** Parkinson's Disease

### Confidence Metrics
- **Probability:** Raw model output (0.0 to 1.0)
- **Confidence:** Percentage confidence in the prediction

### Example Output
```
=== PREDICTION RESULT ===
Diagnosis: Healthy/Control
Confidence: 85.23%
Raw probability: 0.1477

[INFO] Low probability of Parkinson's disease.
Recommendation: Continue regular health monitoring.
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Model Files Not Found
```
[ERROR] Model files not found. Please run the training pipeline first.
```
**Solution:** Run `python run_complete_pipeline.py`

#### 2. File Format Errors
```
[ERROR] Expected 7 columns, got 5
```
**Solution:** Check spiral file format (7 semicolon-separated columns)

#### 3. Missing Voice Features
```
[WARNING] Missing voice features: ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)']
```
**Solution:** Ensure CSV contains all 22 required voice features

#### 4. Web App Not Starting
```
ModuleNotFoundError: No module named 'flask'
```
**Solution:** Install Flask: `pip install Flask`

### Performance Tips

1. **File Size:** Keep files under 16MB for web upload
2. **Data Quality:** Ensure clean, complete data for best results
3. **Feature Extraction:** Use the provided functions for consistent results

## 🧪 Testing

### Test with Example Data
```bash
python predict_new_data.py --example
```

### Test Web Application
1. Start server: `python web_app.py`
2. Visit: `http://localhost:5000`
3. Upload test files
4. Verify predictions

### Test Python Functions
```python
from predict import example_prediction
example_prediction()
```

## 📈 Model Performance

### Expected Accuracy
- **Combined Model:** ~95% (spiral + voice features)
- **Voice Only:** ~92%
- **Spiral Only:** ~81%

### Feature Importance
- **Top Spiral Features:** path_length, vel_std, pres_mean
- **Top Voice Features:** MDVP:Fo(Hz), spread1, PPE

## 🔒 Security & Privacy

### Data Handling
- Uploaded files are automatically deleted after processing
- No data is stored permanently
- All processing is done locally

### Medical Disclaimer
⚠️ **Important:** This system provides AI predictions for research purposes only. 
It should not replace professional medical diagnosis. Always consult healthcare 
professionals for proper evaluation.

## 📞 Support

### Getting Help
1. Check this usage guide
2. Review error messages carefully
3. Verify file formats match requirements
4. Ensure all dependencies are installed

### File Structure
```
pd-early-detection/
├── models/                          # Trained models
│   ├── combined_parkinsons_model.pkl
│   └── combined_parkinsons_scaler.pkl
├── templates/                       # Web app templates
│   └── index.html
├── uploads/                         # Temporary uploads
├── predict_new_data.py             # Command-line prediction
├── web_app.py                      # Web application
├── predict.py                      # Python functions
└── run_complete_pipeline.py        # Training pipeline
```

## 🎉 Success Stories

### Use Cases
- **Research:** Academic studies on Parkinson's detection
- **Screening:** Preliminary assessment tool
- **Education:** Teaching machine learning in healthcare
- **Development:** Building more advanced diagnostic systems

### Best Practices
1. **Data Quality:** Use high-quality, properly formatted data
2. **Validation:** Cross-validate results with medical professionals
3. **Continuous Learning:** Retrain models with new data
4. **Ethical Use:** Follow medical ethics guidelines

---

**Happy Predicting! 🚀**
