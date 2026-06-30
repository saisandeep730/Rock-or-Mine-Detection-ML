import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_score, recall_score, f1_score

data_path = 'data/sonar_data.csv'
column_names = [f'Freq_{i}' for i in range(1, 61)] + ['Label']
df = pd.read_csv(data_path, header=None, names=column_names)
feature_cols = [c for c in df.columns if c != 'Label']
X = df[feature_cols].values
y = df['Label'].map({'R': 0, 'M': 1}).values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train_scaled, y_train)
lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_scaled, y_train)

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 120

# 1. Class Distribution
plt.figure(figsize=(6, 4))
colors = ['#2ecc71', '#e74c3c']
ax = sns.countplot(data=df, x='Label', palette=colors, edgecolor='black')
for p in ax.patches:
    ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.title('Class Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Object Type')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('images/class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Correlation Heatmap
corr_matrix = df[feature_cols].corr()
plt.figure(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0,
            square=True, linewidths=0.3, cbar_kws={'shrink': 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Confusion Matrix - Logistic Regression
y_pred_lr = lr.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Rock', 'Mine'], yticklabels=['Rock', 'Mine'])
plt.title('Logistic Regression - Confusion Matrix', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('images/confusion_matrix_logistic_regression.png', dpi=150, bbox_inches='tight')
plt.close()

# 4. Confusion Matrix - Random Forest
y_pred_rf = rf.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Rock', 'Mine'], yticklabels=['Rock', 'Mine'])
plt.title('Random Forest - Confusion Matrix', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('images/confusion_matrix_random_forest.png', dpi=150, bbox_inches='tight')
plt.close()

# 5. ROC Curve - Random Forest
y_proba_rf = rf.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba_rf)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Random Forest - ROC Curve', fontsize=12, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/roc_curve_random_forest.png', dpi=150, bbox_inches='tight')
plt.close()

# 6. Feature Importance
importances = rf.feature_importances_
top_indices = np.argsort(importances)[-10:]
plt.figure(figsize=(8, 5))
plt.barh(range(10), importances[top_indices], color='teal', edgecolor='black')
plt.yticks(range(10), [feature_cols[i] for i in top_indices])
plt.xlabel('Importance Score')
plt.title('Top 10 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# 7. Accuracy comparison
results = {
    'Logistic\nRegression': {
        'accuracy': lr.score(X_test_scaled, y_test),
        'precision': precision_score(y_test, y_pred_lr),
        'recall': recall_score(y_test, y_pred_lr),
        'f1': f1_score(y_test, y_pred_lr)
    },
    'Random\nForest': {
        'accuracy': rf.score(X_test_scaled, y_test),
        'precision': precision_score(y_test, y_pred_rf),
        'recall': recall_score(y_test, y_pred_rf),
        'f1': f1_score(y_test, y_pred_rf)
    }
}
metrics_df = pd.DataFrame(results).T
metrics_df.plot(kind='bar', figsize=(10, 6), edgecolor='black', linewidth=0.8)
plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Score')
plt.xlabel('Model')
plt.ylim(0, 1)
plt.legend(loc='lower right', title='Metric')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('images/accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# 8. Mean features by class
mean_by_class = df.groupby('Label')[feature_cols].mean()
plt.figure(figsize=(14, 5))
mean_by_class.T.plot(kind='line', marker='o', ax=plt.gca())
plt.title('Mean Feature Values: Rock vs Mine', fontsize=14, fontweight='bold')
plt.xlabel('Feature Index')
plt.ylabel('Mean Value')
plt.legend(title='Class')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/mean_features_by_class.png', dpi=150, bbox_inches='tight')
plt.close()

# 9. Boxplots for first 10 features
fig, axes = plt.subplots(2, 5, figsize=(16, 8))
axes = axes.flatten()
colors_box = ['#2ecc71', '#e74c3c']
for i, col in enumerate(feature_cols[:10]):
    sns.boxplot(data=df, x='Label', y=col, palette=colors_box, ax=axes[i])
    axes[i].set_title(col, fontsize=10)
plt.suptitle('Feature Boxplots by Class (First 10 Features)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('images/boxplots.png', dpi=150, bbox_inches='tight')
plt.close()

# 10. Feature Distributions
df[feature_cols].hist(figsize=(16, 12), bins=30, color='steelblue', edgecolor='black', linewidth=0.3)
plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('images/feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# 11. Dataset preview (saved as table image)
fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
table_data = df.head(5).values
table = ax.table(cellText=table_data, colLabels=df.columns, loc='center',
                 cellLoc='center', rowLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.2, 1.5)
for key, cell in table.get_celld().items():
    if key[0] == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
plt.title('Dataset Preview (First 5 Rows)', fontsize=14, fontweight='bold', pad=20)
plt.savefig('images/dataset_preview.png', dpi=150, bbox_inches='tight')
plt.close()

print('All images generated successfully!')
