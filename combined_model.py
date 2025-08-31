import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=== Multi-Modal Parkinson's Disease Detection - Combined Features ===\n")

# Step 1: Load Individual Datasets
print("=== Loading Individual Datasets ===")
spiral = pd.read_csv('data/parkinsons_spiral/dynamic_spiral_features.csv')
voice = pd.read_csv('data/parkinsons_voice/processed_voice_features.csv')

print(f"Spiral dataset shape: {spiral.shape}")
print(f"Voice dataset shape: {voice.shape}")
print(f"Spiral features: {list(spiral.columns)}")
print(f"Voice features: {list(voice.columns)}")

# Step 2: Merge Features
print("\n=== Merging Features ===")
# Drop label from voice dataset and keep only features
voice_features = voice.drop(columns=['status'])

# Combine features horizontally (concatenate columns)
combined = pd.concat([spiral, voice_features], axis=1)
combined['label'] = spiral['label']  # target variable

print(f"Combined dataset shape: {combined.shape}")
print(f"Total features: {combined.shape[1] - 1}")  # -1 for label column
print(f"Class distribution:\n{combined['label'].value_counts()}")

# Check for any missing values
missing_values = combined.isnull().sum()
if missing_values.sum() > 0:
    print(f"\nMissing values found: {missing_values[missing_values > 0]}")
    # Fill missing values with median
    combined = combined.fillna(combined.median())
    print("Missing values filled with median")
else:
    print("\nNo missing values found")

# Step 3: Preprocess Data
print("\n=== Preprocessing Data ===")
X = combined.drop(columns=['label'])
y = combined['label']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print(f"Features standardized successfully")
print(f"Feature ranges after scaling:")
print(f"Min: {X_scaled_df.min().min():.3f}, Max: {X_scaled_df.max().max():.3f}")

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Step 4: Train Multiple Classifiers
print("\n" + "="*60)
print("MULTI-MODAL MODEL TRAINING & EVALUATION")
print("="*60)

# Initialize models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}

# Train and evaluate each model
results = {}
for name, model in models.items():
    print(f"\n--- Training {name} on Combined Features ---")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"Classification Report:")
    print(classification_report(y_test, y_pred))

# Step 5: Feature Importance Analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Get feature importance from Random Forest (best for this)
rf_model = results['Random Forest']['model']
importance = rf_model.feature_importances_
feature_names = X.columns

# Create feature importance DataFrame
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values('importance', ascending=False)

print("\nTop 15 Combined Features:")
print(feature_importance.head(15))

# Separate spiral and voice features for analysis
spiral_features = [col for col in feature_names if col in spiral.columns and col != 'label']
voice_features = [col for col in feature_names if col in voice.columns]

spiral_importance = feature_importance[feature_importance['feature'].isin(spiral_features)]
voice_importance = feature_importance[feature_importance['feature'].isin(voice_features)]

print(f"\nTop 5 Spiral Features in Combined Model:")
print(spiral_importance.head())

print(f"\nTop 5 Voice Features in Combined Model:")
print(voice_importance.head())

# Step 6: Model Comparison
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

comparison_data = []
for name in models.keys():
    comparison_data.append({
        'Model': name,
        'Accuracy': results[name]['accuracy'],
        'CV_Mean': results[name]['cv_mean'],
        'CV_Std': results[name]['cv_std']
    })

comparison_df = pd.DataFrame(comparison_data)
print("\nModel Performance Comparison:")
print(comparison_df.to_string(index=False))

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
best_model = results[best_model_name]['model']
best_accuracy = results[best_model_name]['accuracy']

print(f"\nBest Model: {best_model_name} (Accuracy: {best_accuracy:.4f})")

# Step 7: Create Visualizations
print("\n=== Creating Visualizations ===")

# Create figure with subplots
fig = plt.figure(figsize=(20, 12))

# 1. Model Accuracy Comparison
plt.subplot(2, 3, 1)
model_names = list(results.keys())
accuracies = [results[name]['accuracy'] for name in model_names]
colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']

plt.bar(model_names, accuracies, color=colors, alpha=0.8)
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.title('Model Accuracy Comparison')
plt.ylim(0, 1)
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
plt.xticks(rotation=45)

# 2. Cross-validation scores
plt.subplot(2, 3, 2)
cv_means = [results[name]['cv_mean'] for name in model_names]
cv_stds = [results[name]['cv_std'] for name in model_names]

plt.bar(model_names, cv_means, yerr=cv_stds, color=colors, alpha=0.8, capsize=5)
plt.xlabel('Models')
plt.ylabel('CV Accuracy')
plt.title('Cross-Validation Accuracy')
plt.ylim(0, 1)
plt.xticks(rotation=45)

# 3. Top Combined Features
plt.subplot(2, 3, 3)
top_features = feature_importance.head(10)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 10 Combined Features')
plt.gca().invert_yaxis()

# 4. Spiral vs Voice Feature Importance
plt.subplot(2, 3, 4)
spiral_avg = spiral_importance['importance'].mean()
voice_avg = voice_importance['importance'].mean()

plt.bar(['Spiral Features', 'Voice Features'], [spiral_avg, voice_avg], 
        color=['skyblue', 'lightcoral'], alpha=0.8)
plt.ylabel('Average Importance')
plt.title('Average Feature Importance by Modality')
for i, v in enumerate([spiral_avg, voice_avg]):
    plt.text(i, v + 0.001, f'{v:.3f}', ha='center', va='bottom')

# 5. Confusion Matrix - Best Model
plt.subplot(2, 3, 5)
cm = confusion_matrix(y_test, results[best_model_name]['predictions'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {best_model_name}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# 6. ROC Curves
plt.subplot(2, 3, 6)
for name in models.keys():
    if results[name]['probabilities'] is not None:
        fpr, tpr, _ = roc_curve(y_test, results[name]['probabilities'])
        auc = roc_auc_score(y_test, results[name]['probabilities'])
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Combined Features')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/combined_model_analysis.png', dpi=300, bbox_inches='tight')
print("Combined model analysis saved to reports/combined_model_analysis.png")

# Step 8: Save Results and Model
print("\n=== Saving Results and Model ===")

# Save comparison results
comparison_df.to_csv('reports/combined_model_comparison.csv', index=False)

# Save feature importance
feature_importance.to_csv('reports/combined_feature_importance.csv', index=False)

# Save best model
joblib.dump(best_model, 'models/combined_parkinsons_model.pkl')
joblib.dump(scaler, 'models/combined_parkinsons_scaler.pkl')

# Save model info
model_info = {
    'Best_Model': best_model_name,
    'Best_Accuracy': best_accuracy,
    'Total_Features': X.shape[1],
    'Spiral_Features': len(spiral_features),
    'Voice_Features': len(voice_features),
    'Training_Samples': X_train.shape[0],
    'Test_Samples': X_test.shape[0]
}

model_info_df = pd.DataFrame(list(model_info.items()), columns=['Metric', 'Value'])
model_info_df.to_csv('reports/combined_model_info.csv', index=False)

print("Results saved to reports/ directory")
print("Best model saved to models/combined_parkinsons_model.pkl")
print("Scaler saved to models/combined_parkinsons_scaler.pkl")

# Step 9: Performance Summary
print("\n" + "="*60)
print("PERFORMANCE SUMMARY")
print("="*60)
print(f"[+] Combined dataset: {combined.shape[0]} samples, {combined.shape[1]-1} features")
print(f"[+] Spiral features: {len(spiral_features)}")
print(f"[+] Voice features: {len(voice_features)}")
print(f"[+] Best model: {best_model_name}")
print(f"[+] Best accuracy: {best_accuracy:.4f}")
print(f"[+] Cross-validation: {results[best_model_name]['cv_mean']:.4f} (+/- {results[best_model_name]['cv_std']*2:.4f})")

# Compare with individual models
print(f"\n[+] Comparison with individual models:")
print(f"    - Spiral only (from previous): ~81.25%")
print(f"    - Voice only (from previous): ~92.31%")
print(f"    - Combined model: {best_accuracy:.2%}")

improvement_over_spiral = ((best_accuracy - 0.8125) / 0.8125) * 100
improvement_over_voice = ((best_accuracy - 0.9231) / 0.9231) * 100

print(f"\n[+] Improvement:")
print(f"    - Over spiral: {improvement_over_spiral:+.1f}%")
print(f"    - Over voice: {improvement_over_voice:+.1f}%")

print("="*60)
