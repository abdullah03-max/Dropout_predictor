import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


# 1. Load dataset from CSV file
data = pd.read_csv("dataset.csv")


# 2. Show basic dataset information
print("=== First 5 rows ===")
print(data.head())

print("\n=== Dataset shape ===")
print(data.shape)

print("\n=== Missing values in each column ===")
print(data.isnull().sum())


# 3. Preprocess data: separate features (X) and target (y)
feature_columns = ["Attendance", "GPA", "Assignments", "StudyHours"]
target_column = "Dropout"

X = data[feature_columns]
y = data[target_column]


# Optional conversion to NumPy arrays (not required, but helpful for learning)
X = np.array(X)
y = np.array(y)


# 4. Split dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42
)


# 5. Train Multiple Models and Compare
print("\n" + "="*60)
print("TRAINING AND COMPARING MODELS")
print("="*60)

# Model 1: Logistic Regression
print("\n[Logistic Regression] Training...")
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)

# Model 2: Random Forest
print("[Random Forest] Training...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


# 6. Evaluate both models
print("\n" + "="*60)
print("MODEL PERFORMANCE COMPARISON")
print("="*60)

# Logistic Regression Evaluation
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)
lr_cm = confusion_matrix(y_test, lr_pred)

print("\n1. LOGISTIC REGRESSION")
print("-" * 40)
print(f"Accuracy: {lr_accuracy:.4f} ({lr_accuracy*100:.2f}%)")
print("Confusion Matrix:")
print(lr_cm)

# Random Forest Evaluation
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_cm = confusion_matrix(y_test, rf_pred)

print("\n2. RANDOM FOREST")
print("-" * 40)
print(f"Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
print("Confusion Matrix:")
print(rf_cm)

# Compare and show winner
print("\n" + "="*60)
print("MODEL COMPARISON RESULTS")
print("="*60)

accuracy_diff = abs(lr_accuracy - rf_accuracy)
if rf_accuracy > lr_accuracy:
    winner = "Random Forest"
    better_model = rf_model
    better_pred = rf_pred
else:
    winner = "Logistic Regression"
    better_model = lr_model
    better_pred = lr_pred

print(f"\nLogistic Regression Accuracy: {lr_accuracy*100:.2f}%")
print(f"Random Forest Accuracy:       {rf_accuracy*100:.2f}%")
print(f"\nDifference: {accuracy_diff*100:.2f}%")
print(f"\nWINNER: {winner}")
print(f"Better Accuracy: {max(lr_accuracy, rf_accuracy)*100:.2f}%")


# 7. Predict dropout risk for a new student using BEST model
# Input format: [Attendance, GPA, Assignments, StudyHours]
new_student = np.array([[60, 2.0, 50, 1]])

# Prediction using Logistic Regression
lr_prediction = lr_model.predict(new_student)[0]
lr_probability = lr_model.predict_proba(new_student)[0]

# Prediction using Random Forest
rf_prediction = rf_model.predict(new_student)[0]
rf_probability = rf_model.predict_proba(new_student)[0]

print("\n" + "="*60)
print("NEW STUDENT PREDICTION TEST")
print("="*60)
print("Input: Attendance=60, GPA=2.0, Assignments=50, StudyHours=1")
print("\n[Logistic Regression] Prediction:")
print(f"  Result: {'Low Risk' if lr_prediction == 0 else 'High Risk'}")
print(f"  Confidence: {max(lr_probability)*100:.2f}%")

print("\n[Random Forest] Prediction:")
print(f"  Result: {'Low Risk' if rf_prediction == 0 else 'High Risk'}")
print(f"  Confidence: {max(rf_probability)*100:.2f}%")

print("\nFinal Prediction (using best model):")
final_pred = better_model.predict(new_student)[0]
print(f"  Result: {'Low Risk' if final_pred == 0 else 'High Risk'}")


# 8. Visualizations: Compare both models
try:
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Model Comparison: Logistic Regression vs Random Forest", fontsize=16, fontweight='bold')
    
    # 1. Accuracy Comparison Bar Chart
    ax1 = axes[0, 0]
    models = ['Logistic\nRegression', 'Random\nForest']
    accuracies = [lr_accuracy*100, rf_accuracy*100]
    colors = ['#3498db' if lr_accuracy >= rf_accuracy else '#e74c3c', 
              '#2ecc71' if rf_accuracy >= lr_accuracy else '#95a5a6']
    
    bars = ax1.bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Accuracy (%)', fontweight='bold')
    ax1.set_title('Accuracy Comparison', fontweight='bold')
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # 2. Attendance vs Dropout Scatter
    ax2 = axes[0, 1]
    dropout_0 = data[data["Dropout"] == 0]
    dropout_1 = data[data["Dropout"] == 1]
    
    ax2.scatter(dropout_0["Attendance"], dropout_0["Dropout"], 
               label="Low Risk", color="green", s=100, alpha=0.6)
    ax2.scatter(dropout_1["Attendance"], dropout_1["Dropout"], 
               label="High Risk", color="red", s=100, alpha=0.6)
    
    ax2.set_xlabel("Attendance (%)", fontweight='bold')
    ax2.set_ylabel("Dropout Status", fontweight='bold')
    ax2.set_title("Attendance vs Dropout Risk", fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. False Positives vs True Positives
    ax3 = axes[1, 0]
    lr_tn, lr_fp, lr_fn, lr_tp = lr_cm.ravel()
    rf_tn, rf_fp, rf_fn, rf_tp = rf_cm.ravel()
    
    x = np.arange(2)
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, [lr_tp, rf_tp], width, label='True Positive', color='#2ecc71', alpha=0.8)
    bars2 = ax3.bar(x + width/2, [lr_fn, rf_fn], width, label='False Negative', color='#e74c3c', alpha=0.8)
    
    ax3.set_ylabel('Count', fontweight='bold')
    ax3.set_title('Prediction Results Comparison', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Logistic Reg', 'Random Forest'])
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Model Performance Summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = f"""
    MODEL COMPARISON SUMMARY
    {'='*40}
    
    🔵 LOGISTIC REGRESSION
    • Accuracy: {lr_accuracy*100:.2f}%
    • True Positives: {lr_tp}
    • False Negatives: {lr_fn}
    • Speed: ⚡ Very Fast
    
    🌲 RANDOM FOREST
    • Accuracy: {rf_accuracy*100:.2f}%
    • True Positives: {rf_tp}
    • False Negatives: {rf_fn}
    • Speed: ⏱ Moderate
    
    {'='*40}
    🏆 WINNER: {winner}
    Better Accuracy: {max(lr_accuracy, rf_accuracy)*100:.2f}%
    Improvement: +{accuracy_diff*100:.2f}%
    """
    
    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150, bbox_inches='tight')
    print("\n✅ Visualization saved to: model_comparison.png")
    
except Exception as e:
    print(f"\n❌ Visualization error: {e}")
    print("Note: Visualization is optional. Model comparison completed successfully!")


# 9. Advanced Visualizations: Correlation, Feature Importance, Confusion Matrix
print("\n" + "="*60)
print("ADVANCED VISUALIZATIONS")
print("="*60)

try:
    # Create a large figure with multiple subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Set style for seaborn
    sns.set_style("whitegrid")
    
    # ===== 1. CORRELATION HEATMAP =====
    ax1 = fig.add_subplot(gs[0, :2])
    
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax1, cbar_kws={'label': 'Correlation'})
    ax1.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=10)
    
    # ===== 2. CORRELATION INFO TEXT BOX =====
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    # Extract key correlations with Dropout
    dropout_corr = correlation_matrix['Dropout'].sort_values(ascending=False)
    
    corr_text = "CORRELATION WITH DROPOUT\n" + "="*30 + "\n\n"
    for feature, corr in dropout_corr.items():
        if feature != 'Dropout':
            symbol = "📈" if corr > 0 else "📉"
            corr_text += f"{symbol} {feature}: {corr:.3f}\n"
    
    ax2.text(0.05, 0.95, corr_text, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    # ===== 3. RANDOM FOREST FEATURE IMPORTANCE =====
    ax3 = fig.add_subplot(gs[1, :2])
    
    feature_names = np.array(feature_columns)
    feature_importance = rf_model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=True)
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
    sns.barplot(data=importance_df, x='Importance', y='Feature', palette=colors, ax=ax3)
    ax3.set_title('Random Forest - Feature Importance', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Importance Score', fontweight='bold')
    
    # Add value labels on bars
    for i, (idx, row) in enumerate(importance_df.iterrows()):
        ax3.text(row['Importance'], i, f" {row['Importance']:.3f}", 
                va='center', fontweight='bold')
    
    # ===== 4. FEATURE IMPORTANCE TEXT BOX =====
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    
    imp_text = "FEATURE IMPORTANCE\n" + "="*30 + "\n\n"
    for idx, row in importance_df.sort_values('Importance', ascending=False).iterrows():
        rank_symbol = ["🥇", "🥈", "🥉"]
        rank = list(importance_df.index).index(idx)
        symbol = rank_symbol[rank] if rank < 3 else f"{rank+1}."
        imp_text += f"{symbol} {row['Feature']}\n   {row['Importance']:.1%}\n\n"
    
    ax4.text(0.05, 0.95, imp_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # ===== 5. LOGISTIC REGRESSION - CONFUSION MATRIX HEATMAP =====
    ax5 = fig.add_subplot(gs[2, 0])
    
    sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax5,
                xticklabels=['Predicted Low Risk', 'Predicted High Risk'],
                yticklabels=['Actual Low Risk', 'Actual High Risk'])
    ax5.set_title(f'Logistic Regression\nConfusion Matrix\nAccuracy: {lr_accuracy*100:.2f}%', 
                  fontsize=12, fontweight='bold')
    ax5.set_ylabel('True Label', fontweight='bold')
    ax5.set_xlabel('Predicted Label', fontweight='bold')
    
    # ===== 6. RANDOM FOREST - CONFUSION MATRIX HEATMAP =====
    ax6 = fig.add_subplot(gs[2, 1])
    
    sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Greens', cbar=False, ax=ax6,
                xticklabels=['Predicted Low Risk', 'Predicted High Risk'],
                yticklabels=['Actual Low Risk', 'Actual High Risk'])
    ax6.set_title(f'Random Forest\nConfusion Matrix\nAccuracy: {rf_accuracy*100:.2f}%', 
                  fontsize=12, fontweight='bold')
    ax6.set_ylabel('True Label', fontweight='bold')
    ax6.set_xlabel('Predicted Label', fontweight='bold')
    
    # ===== 7. CONFUSION MATRIX METRICS =====
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    # Calculate metrics
    lr_tn, lr_fp, lr_fn, lr_tp = lr_cm.ravel()
    rf_tn, rf_fp, rf_fn, rf_tp = rf_cm.ravel()
    
    lr_precision = lr_tp / (lr_tp + lr_fp) if (lr_tp + lr_fp) > 0 else 0
    lr_recall = lr_tp / (lr_tp + lr_fn) if (lr_tp + lr_fn) > 0 else 0
    
    rf_precision = rf_tp / (rf_tp + rf_fp) if (rf_tp + rf_fp) > 0 else 0
    rf_recall = rf_tp / (rf_tp + rf_fn) if (rf_tp + rf_fn) > 0 else 0
    
    metrics_text = "CONFUSION MATRIX METRICS\n" + "="*35 + "\n\n"
    metrics_text += "🔵 LOGISTIC REGRESSION:\n"
    metrics_text += f"  True Positives: {lr_tp}\n"
    metrics_text += f"  False Positives: {lr_fp}\n"
    metrics_text += f"  True Negatives: {lr_tn}\n"
    metrics_text += f"  False Negatives: {lr_fn}\n"
    metrics_text += f"  Precision: {lr_precision:.3f}\n"
    metrics_text += f"  Recall: {lr_recall:.3f}\n\n"
    
    metrics_text += "🌲 RANDOM FOREST:\n"
    metrics_text += f"  True Positives: {rf_tp}\n"
    metrics_text += f"  False Positives: {rf_fp}\n"
    metrics_text += f"  True Negatives: {rf_tn}\n"
    metrics_text += f"  False Negatives: {rf_fn}\n"
    metrics_text += f"  Precision: {rf_precision:.3f}\n"
    metrics_text += f"  Recall: {rf_recall:.3f}"
    
    ax7.text(0.05, 0.95, metrics_text, transform=ax7.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    
    # Main title
    fig.suptitle('Advanced Analytics: Correlations, Features & Confusion Matrices', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig("advanced_analysis.png", dpi=150, bbox_inches='tight')
    print("\n✅ Advanced visualization saved to: advanced_analysis.png")
    
    # Print detailed metrics
    print("\n" + "="*60)
    print("DETAILED MODEL METRICS")
    print("="*60)
    
    print("\n📊 LOGISTIC REGRESSION METRICS:")
    print(f"  Precision: {lr_precision:.4f} (of positive predictions, how many are correct)")
    print(f"  Recall: {lr_recall:.4f} (of actual positives, how many we caught)")
    
    print("\n🌲 RANDOM FOREST METRICS:")
    print(f"  Precision: {rf_precision:.4f}")
    print(f"  Recall: {rf_recall:.4f}")
    
    print("\n📈 FEATURE CORRELATIONS WITH DROPOUT:")
    for feature, corr in dropout_corr.items():
        if feature != 'Dropout':
            print(f"  {feature}: {corr:.4f}")
    
    print("\n🎯 TOP IMPORTANT FEATURES (Random Forest):")
    for idx, row in importance_df.sort_values('Importance', ascending=False).iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.2%}")
    
except Exception as e:
    print(f"\n❌ Advanced visualization error: {e}")
    import traceback
    traceback.print_exc()
    print("Note: Advanced visualizations are optional!")