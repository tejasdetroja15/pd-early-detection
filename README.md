# Parkinson's Disease Early Detection

A comprehensive machine learning project for early detection of Parkinson's disease using multiple data modalities including spiral drawing analysis, voice analysis, and telemonitoring data.

## 📊 Dataset Overview

This project uses three main datasets:

1. **Spiral Drawing Data** (130 files)
   - Dynamic spiral images: 25 PNG files
   - Static spiral images: 25 PNG files  
   - Text data files: 80 files across 3 categories:
     - Control Group (C): 15 samples
     - Healthy Group (H): 40 samples
     - Parkinson's Group (P): 25 samples

2. **Voice Data** (2 files)
   - `parkinsons.data`: Voice features dataset
   - `parkinsons.names`: Feature descriptions

3. **Telemonitoring Data** (2 files)
   - `parkinsons_updrs.data`: UPDRS dataset
   - `parkinsons_updrs.names`: Feature descriptions

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Feature Extraction
```bash
python first.py
```
This extracts features from spiral drawing data and saves them to `data/parkinsons_spiral/dynamic_spiral_features.csv`

### 3. Run Voice Preprocessing and Model Training
```bash
python voice_preprocessing.py
```
This processes voice data and trains baseline models on both spiral and voice features.

## 📁 Project Structure

```
pd-early-detection/
├── 📁 data/
│   ├── 📁 parkinsons_spiral/
│   │   ├── 📁 dynamic/
│   │   │   └── 📁 spiral_images/
│   │   │       ├── 📁 C/ (Control Group)
│   │   │       ├── 📁 H/ (Healthy Group)
│   │   │       ├── 📁 P/ (Parkinson's Group)
│   │   │       └── 🖼️ d1.png - d25.png
│   │   ├── 📁 static/
│   │   │   └── 📁 spiral_images/
│   │   │       └── 🖼️ s1.png - s25.png
│   │   └── 📄 dynamic_spiral_features.csv
│   ├── 📁 parkinsons_telemonitoring/
│   │   ├── 📄 parkinsons_updrs.data
│   │   └── 📄 parkinsons_updrs.names
│   └── 📁 parkinsons_voice/
│       ├── 📄 parkinsons.data
│       ├── 📄 parkinsons.names
│       └── 📄 processed_voice_features.csv
├── 📁 notebooks/ (Jupyter notebooks for analysis)
├── 📁 reports/ (Model results and visualizations)
├── 📁 src/ (Source code)
├── 📄 first.py (Spiral feature extraction)
├── 📄 voice_preprocessing.py (Voice preprocessing and modeling)
├── 📄 requirements.txt
└── 📄 README.md
```

## 🔬 Features Extracted

### Spiral Drawing Features
- **Spatial Features**: x_mean, y_mean, x_std, y_std
- **Motion Features**: path_length, vel_mean, vel_std
- **Pressure Features**: pres_mean, pres_std
- **Behavioral Features**: pen_lifts

### Voice Features
- **Fundamental Frequency**: MDVP_Fo_Hz, MDVP_Fhi_Hz, MDVP_Flo_Hz
- **Jitter Measures**: MDVP_Jitter_percent, MDVP_Jitter_Abs, MDVP_RAP, MDVP_PPQ, Jitter_DDP
- **Shimmer Measures**: MDVP_Shimmer, MDVP_Shimmer_dB, Shimmer_APQ3, Shimmer_APQ5, MDVP_APQ, Shimmer_DDA
- **Noise Measures**: NHR, HNR
- **Nonlinear Features**: RPDE, DFA, spread1, spread2, D2, PPE

## 🤖 Machine Learning Models

### Baseline Models
- **Random Forest Classifier** for both spiral and voice data
- **Feature importance analysis**
- **Cross-validation with stratified sampling**

### Model Performance
- Results saved to `reports/baseline_model_results.csv`
- Visualizations saved to `reports/baseline_model_analysis.png`

## 📈 Data Distribution

- **Control**: 15 samples (18.75%)
- **Healthy**: 40 samples (50%)
- **Parkinson's**: 25 samples (31.25%)

## 🔧 Usage Examples

### Feature Extraction
```python
# Extract features from spiral data
python first.py
```

### Voice Preprocessing and Modeling
```python
# Process voice data and train models
python voice_preprocessing.py
```

### Load Processed Data
```python
import pandas as pd

# Load spiral features
spiral_features = pd.read_csv("data/parkinsons_spiral/dynamic_spiral_features.csv")

# Load processed voice features
voice_features = pd.read_csv("data/parkinsons_voice/processed_voice_features.csv")
```

## 📊 Output Files

- `data/parkinsons_spiral/dynamic_spiral_features.csv`: Extracted spiral features
- `data/parkinsons_voice/processed_voice_features.csv`: Processed voice features
- `reports/baseline_model_results.csv`: Model performance results
- `reports/baseline_model_analysis.png`: Visualization of results

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational and research purposes.

## 🔗 References

- UCI Machine Learning Repository: Parkinson's Disease Data Set
- Spiral Drawing Analysis for Parkinson's Disease Detection
- Voice Analysis in Parkinson's Disease

## 📞 Contact

For questions or contributions, please open an issue on GitHub.
