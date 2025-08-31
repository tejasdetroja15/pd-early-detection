import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Step 3.1 - Load the voice dataset
print("=== Loading Voice Dataset ===")

# Load voice data with correct path - the file already has headers
df_voice = pd.read_csv("data/parkinsons_voice/parkinsons.data")

# Drop 'name' column (not needed for modeling)
df_voice = df_voice.drop(columns=['name'])

# Separate features and labels
X_voice = df_voice.drop(columns=['status'])
y_voice = df_voice['status']

print(f"Voice dataset shape: {X_voice.shape}")
print(f"Labels shape: {y_voice.shape}")
print(f"Class distribution:\n{y_voice.value_counts()}")
print(f"Features: {list(X_voice.columns)}")

# Step 3.2 - Standardize Features
print("\n=== Standardizing Voice Features ===")
scaler = StandardScaler()
X_voice_scaled = scaler.fit_transform(X_voice)
X_voice_scaled_df = pd.DataFrame(X_voice_scaled, columns=X_voice.columns)

print("Voice features standardized successfully!")

# Step 4.1 - Load and prepare spiral features
print("\n=== Loading Spiral Features ===")
df_spiral = pd.read_csv("data/parkinsons_spiral/dynamic_spiral_features.csv")
X_spiral = df_spiral.drop(columns=['label'])
y_spiral = df_spiral['label']

print(f"Spiral dataset shape: {X_spiral.shape}")
print(f"Spiral labels shape: {y_spiral.shape}")
print(f"Spiral class distribution:\n{y_spiral.value_counts()}")

# Step 4.2 - Train Random Forest on Spiral Features
print("\n=== Training Random Forest on Spiral Features ===")
X_train_spiral, X_test_spiral, y_train_spiral, y_test_spiral = train_test_split(
    X_spiral, y_spiral, test_size=0.2, random_state=42, stratify=y_spiral
)

rf_spiral = RandomForestClassifier(n_estimators=100, random_state=42)
rf_spiral.fit(X_train_spiral, y_train_spiral)

y_pred_spiral = rf_spiral.predict(X_test_spiral)
spiral_accuracy = accuracy_score(y_test_spiral, y_pred_spiral)

print(f"Spiral Data Accuracy: {spiral_accuracy:.4f}")
print("\nSpiral Classification Report:")
print(classification_report(y_test_spiral, y_pred_spiral))

# Step 4.3 - Train Random Forest on Voice Features
print("\n=== Training Random Forest on Voice Features ===")
X_train_voice, X_test_voice, y_train_voice, y_test_voice = train_test_split(
    X_voice_scaled, y_voice, test_size=0.2, random_state=42, stratify=y_voice
)

rf_voice = RandomForestClassifier(n_estimators=100, random_state=42)
rf_voice.fit(X_train_voice, y_train_voice)

y_pred_voice = rf_voice.predict(X_test_voice)
voice_accuracy = accuracy_score(y_test_voice, y_pred_voice)

print(f"Voice Data Accuracy: {voice_accuracy:.4f}")
print("\nVoice Classification Report:")
print(classification_report(y_test_voice, y_pred_voice))

# Step 4.4 - Feature Importance Analysis
print("\n=== Feature Importance Analysis ===")

# Spiral feature importance
spiral_importance = pd.DataFrame({
    'feature': X_spiral.columns,
    'importance': rf_spiral.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 5 Spiral Features:")
print(spiral_importance.head())

# Voice feature importance
voice_importance = pd.DataFrame({
    'feature': X_voice.columns,
    'importance': rf_voice.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 5 Voice Features:")
print(voice_importance.head())

# Step 4.5 - Save Results
print("\n=== Saving Results ===")

# Save processed voice data
X_voice_scaled_df['status'] = y_voice
X_voice_scaled_df.to_csv("data/parkinsons_voice/processed_voice_features.csv", index=False)

# Save model results
results = {
    'Dataset': ['Spiral', 'Voice'],
    'Accuracy': [spiral_accuracy, voice_accuracy],
    'Model': ['RandomForest', 'RandomForest']
}

results_df = pd.DataFrame(results)
results_df.to_csv("reports/baseline_model_results.csv", index=False)

print("Results saved to reports/baseline_model_results.csv")
print("Processed voice features saved to data/parkinsons_voice/processed_voice_features.csv")

# Step 4.6 - Summary
print("\n=== Summary ===")
print(f"Spiral Model Accuracy: {spiral_accuracy:.4f}")
print(f"Voice Model Accuracy: {voice_accuracy:.4f}")
print(f"Best performing model: {'Voice' if voice_accuracy > spiral_accuracy else 'Spiral'}")

# Create visualization of results
plt.figure(figsize=(12, 5))

# Accuracy comparison
plt.subplot(1, 2, 1)
plt.bar(['Spiral', 'Voice'], [spiral_accuracy, voice_accuracy], color=['skyblue', 'lightcoral'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, v in enumerate([spiral_accuracy, voice_accuracy]):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# Top features for spiral
plt.subplot(1, 2, 2)
top_spiral_features = spiral_importance.head(5)
plt.barh(range(len(top_spiral_features)), top_spiral_features['importance'])
plt.yticks(range(len(top_spiral_features)), top_spiral_features['feature'])
plt.title('Top 5 Spiral Features')
plt.xlabel('Importance')

plt.tight_layout()
plt.savefig('reports/baseline_model_analysis.png', dpi=300, bbox_inches='tight')
print("Visualization saved to reports/baseline_model_analysis.png")
