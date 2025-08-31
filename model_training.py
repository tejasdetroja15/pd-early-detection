import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== Parkinson's Disease Detection - Model Training & Evaluation ===\n")

# Step 5.1 - Load and prepare Spiral Features
print("=== Loading Spiral Features ===")
df_spiral = pd.read_csv("data/parkinsons_spiral/dynamic_spiral_features.csv")
X_spiral = df_spiral.drop(columns=['label'])
y_spiral = df_spiral['label']

print(f"Spiral dataset shape: {X_spiral.shape}")
print(f"Spiral class distribution:\n{y_spiral.value_counts()}")
print(f"Spiral features: {list(X_spiral.columns)}")

# Step 5.2 - Load and prepare Voice Features
print("\n=== Loading Voice Features ===")
df_voice = pd.read_csv("data/parkinsons_voice/processed_voice_features.csv")
X_voice = df_voice.drop(columns=['status'])
y_voice = df_voice['status']

print(f"Voice dataset shape: {X_voice.shape}")
print(f"Voice class distribution:\n{y_voice.value_counts()}")
print(f"Voice features: {list(X_voice.columns)}")

# Step 5.3 - Train and Evaluate Models on Spiral Features
print("\n" + "="*60)
print("SPIRAL FEATURES - MODEL TRAINING & EVALUATION")
print("="*60)

# Train-test split for spiral
X_train_spiral, X_test_spiral, y_train_spiral, y_test_spiral = train_test_split(
    X_spiral, y_spiral, test_size=0.2, random_state=42, stratify=y_spiral
)

# Initialize models for spiral
models_spiral = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}

# Train and evaluate each model on spiral features
spiral_results = {}
for name, model in models_spiral.items():
    print(f"\n--- Training {name} on Spiral Features ---")
    
    # Train model
    model.fit(X_train_spiral, y_train_spiral)
    
    # Predictions
    y_pred = model.predict(X_test_spiral)
    y_pred_proba = model.predict_proba(X_test_spiral)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_spiral, y_pred)
    cv_scores = cross_val_score(model, X_spiral, y_spiral, cv=5, scoring='accuracy')
    
    spiral_results[name] = {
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
    print(classification_report(y_test_spiral, y_pred))

# Step 5.4 - Train and Evaluate Models on Voice Features
print("\n" + "="*60)
print("VOICE FEATURES - MODEL TRAINING & EVALUATION")
print("="*60)

# Train-test split for voice
X_train_voice, X_test_voice, y_train_voice, y_test_voice = train_test_split(
    X_voice, y_voice, test_size=0.2, random_state=42, stratify=y_voice
)

# Initialize models for voice
models_voice = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}

# Train and evaluate each model on voice features
voice_results = {}
for name, model in models_voice.items():
    print(f"\n--- Training {name} on Voice Features ---")
    
    # Train model
    model.fit(X_train_voice, y_train_voice)
    
    # Predictions
    y_pred = model.predict(X_test_voice)
    y_pred_proba = model.predict_proba(X_test_voice)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_voice, y_pred)
    cv_scores = cross_val_score(model, X_voice, y_voice, cv=5, scoring='accuracy')
    
    voice_results[name] = {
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
    print(classification_report(y_test_voice, y_pred))

# Step 5.5 - Feature Importance Analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Spiral feature importance (Random Forest)
rf_spiral = spiral_results['Random Forest']['model']
spiral_importance = pd.DataFrame({
    'feature': X_spiral.columns,
    'importance': rf_spiral.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Spiral Features:")
print(spiral_importance.head(10))

# Voice feature importance (Random Forest)
rf_voice = voice_results['Random Forest']['model']
voice_importance = pd.DataFrame({
    'feature': X_voice.columns,
    'importance': rf_voice.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Voice Features:")
print(voice_importance.head(10))

# Step 5.6 - Model Comparison and Visualization
print("\n" + "="*60)
print("MODEL COMPARISON & VISUALIZATION")
print("="*60)

# Create comparison DataFrame
comparison_data = []
for name in models_spiral.keys():
    comparison_data.append({
        'Model': name,
        'Dataset': 'Spiral',
        'Accuracy': spiral_results[name]['accuracy'],
        'CV_Mean': spiral_results[name]['cv_mean'],
        'CV_Std': spiral_results[name]['cv_std']
    })
    comparison_data.append({
        'Model': name,
        'Dataset': 'Voice',
        'Accuracy': voice_results[name]['accuracy'],
        'CV_Mean': voice_results[name]['cv_mean'],
        'CV_Std': voice_results[name]['cv_std']
    })

comparison_df = pd.DataFrame(comparison_data)
print("\nModel Performance Comparison:")
print(comparison_df.to_string(index=False))

# Step 5.7 - Create Comprehensive Visualizations
print("\n=== Creating Visualizations ===")

# Create figure with subplots
fig = plt.figure(figsize=(20, 15))

# 1. Model Accuracy Comparison
plt.subplot(3, 3, 1)
spiral_acc = [spiral_results[name]['accuracy'] for name in models_spiral.keys()]
voice_acc = [voice_results[name]['accuracy'] for name in models_voice.keys()]
x = np.arange(len(models_spiral.keys()))
width = 0.35

plt.bar(x - width/2, spiral_acc, width, label='Spiral', color='skyblue', alpha=0.8)
plt.bar(x + width/2, voice_acc, width, label='Voice', color='lightcoral', alpha=0.8)
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.title('Model Accuracy Comparison')
plt.xticks(x, list(models_spiral.keys()), rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Cross-validation scores
plt.subplot(3, 3, 2)
spiral_cv = [spiral_results[name]['cv_mean'] for name in models_spiral.keys()]
voice_cv = [voice_results[name]['cv_mean'] for name in models_voice.keys()]
spiral_cv_std = [spiral_results[name]['cv_std'] for name in models_spiral.keys()]
voice_cv_std = [voice_results[name]['cv_std'] for name in models_voice.keys()]

plt.bar(x - width/2, spiral_cv, width, yerr=spiral_cv_std, label='Spiral', color='skyblue', alpha=0.8, capsize=5)
plt.bar(x + width/2, voice_cv, width, yerr=voice_cv_std, label='Voice', color='lightcoral', alpha=0.8, capsize=5)
plt.xlabel('Models')
plt.ylabel('CV Accuracy')
plt.title('Cross-Validation Accuracy')
plt.xticks(x, list(models_spiral.keys()), rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 3. Top Spiral Features
plt.subplot(3, 3, 3)
top_spiral = spiral_importance.head(8)
plt.barh(range(len(top_spiral)), top_spiral['importance'])
plt.yticks(range(len(top_spiral)), top_spiral['feature'])
plt.xlabel('Importance')
plt.title('Top 8 Spiral Features')
plt.gca().invert_yaxis()

# 4. Top Voice Features
plt.subplot(3, 3, 4)
top_voice = voice_importance.head(8)
plt.barh(range(len(top_voice)), top_voice['importance'])
plt.yticks(range(len(top_voice)), top_voice['feature'])
plt.xlabel('Importance')
plt.title('Top 8 Voice Features')
plt.gca().invert_yaxis()

# 5. Confusion Matrix - Best Spiral Model
plt.subplot(3, 3, 5)
best_spiral_model = max(spiral_results.keys(), key=lambda x: spiral_results[x]['accuracy'])
cm_spiral = confusion_matrix(y_test_spiral, spiral_results[best_spiral_model]['predictions'])
sns.heatmap(cm_spiral, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {best_spiral_model} (Spiral)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# 6. Confusion Matrix - Best Voice Model
plt.subplot(3, 3, 6)
best_voice_model = max(voice_results.keys(), key=lambda x: voice_results[x]['accuracy'])
cm_voice = confusion_matrix(y_test_voice, voice_results[best_voice_model]['predictions'])
sns.heatmap(cm_voice, annot=True, fmt='d', cmap='Reds')
plt.title(f'Confusion Matrix - {best_voice_model} (Voice)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# 7. ROC Curves
plt.subplot(3, 3, 7)
for name in models_spiral.keys():
    if spiral_results[name]['probabilities'] is not None:
        fpr, tpr, _ = roc_curve(y_test_spiral, spiral_results[name]['probabilities'])
        auc = roc_auc_score(y_test_spiral, spiral_results[name]['probabilities'])
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Spiral Features')
plt.legend()
plt.grid(True, alpha=0.3)

# 8. ROC Curves for Voice
plt.subplot(3, 3, 8)
for name in models_voice.keys():
    if voice_results[name]['probabilities'] is not None:
        fpr, tpr, _ = roc_curve(y_test_voice, voice_results[name]['probabilities'])
        auc = roc_auc_score(y_test_voice, voice_results[name]['probabilities'])
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Voice Features')
plt.legend()
plt.grid(True, alpha=0.3)

# 9. Dataset Comparison
plt.subplot(3, 3, 9)
datasets = ['Spiral', 'Voice']
best_accuracies = [
    max(spiral_results[name]['accuracy'] for name in spiral_results.keys()),
    max(voice_results[name]['accuracy'] for name in voice_results.keys())
]
colors = ['skyblue', 'lightcoral']
plt.bar(datasets, best_accuracies, color=colors, alpha=0.8)
plt.ylabel('Best Accuracy')
plt.title('Best Model Performance by Dataset')
for i, v in enumerate(best_accuracies):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/comprehensive_model_analysis.png', dpi=300, bbox_inches='tight')
print("Comprehensive analysis saved to reports/comprehensive_model_analysis.png")

# Step 5.8 - Save Results
print("\n=== Saving Results ===")

# Save comparison results
comparison_df.to_csv('reports/model_comparison_results.csv', index=False)

# Save feature importance
spiral_importance.to_csv('reports/spiral_feature_importance.csv', index=False)
voice_importance.to_csv('reports/voice_feature_importance.csv', index=False)

# Save best models info
best_models = {
    'Best_Spiral_Model': best_spiral_model,
    'Best_Spiral_Accuracy': spiral_results[best_spiral_model]['accuracy'],
    'Best_Voice_Model': best_voice_model,
    'Best_Voice_Accuracy': voice_results[best_voice_model]['accuracy'],
    'Best_Overall_Dataset': 'Voice' if voice_results[best_voice_model]['accuracy'] > spiral_results[best_spiral_model]['accuracy'] else 'Spiral'
}

best_models_df = pd.DataFrame(list(best_models.items()), columns=['Metric', 'Value'])
best_models_df.to_csv('reports/best_models_summary.csv', index=False)

print("Results saved to reports/ directory")
print(f"Best Spiral Model: {best_spiral_model} (Accuracy: {spiral_results[best_spiral_model]['accuracy']:.4f})")
print(f"Best Voice Model: {best_voice_model} (Accuracy: {voice_results[best_voice_model]['accuracy']:.4f})")
print(f"Best Overall Dataset: {best_models['Best_Overall_Dataset']}")

# Step 5.9 - Final Summary
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"[+] Successfully trained and evaluated {len(models_spiral)} models on both datasets")
print(f"[+] Spiral dataset: {X_spiral.shape[0]} samples, {X_spiral.shape[1]} features")
print(f"[+] Voice dataset: {X_voice.shape[0]} samples, {X_voice.shape[1]} features")
print(f"[+] Generated comprehensive visualizations and reports")
print(f"[+] Best performing model: {best_models['Best_Overall_Dataset']} dataset")
print("="*60)
