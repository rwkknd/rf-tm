import seaborn as sns
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix
from matplotlib.table import Table



sys.stdout.reconfigure(encoding='utf-8')
df = pd.read_csv("Wilson_disease_dataset.csv")
df = df.dropna()
X = df.drop(columns=['Is_Wilson_Disease'])
y = df['Is_Wilson_Disease']

for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna()


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

def detect_leak_features_cv(X, y, auc_threshold=0.9, min_auc_count=2):
    leak_candidates = []
    
    for col in X.columns:
        aucs = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for train_idx, test_idx in skf.split(X, y):
            model = DecisionTreeClassifier(max_depth=1, random_state=42)
            model.fit(X.iloc[train_idx][[col]], y.iloc[train_idx])
            try:
                y_prob = model.predict_proba(X.iloc[test_idx][[col]])[:, 1]
                auc = roc_auc_score(y.iloc[test_idx], y_prob)
            except:
                auc = 0.5  
            aucs.append(auc)
        
        if sum([a > auc_threshold for a in aucs]) >= min_auc_count:
            leak_candidates.append((col, sum(aucs)/len(aucs))) 

    return leak_candidates

leak_candidates = detect_leak_features_cv(X, y)
if leak_candidates:
    leak_features = [feat for feat, auc_val in leak_candidates]
    X = X.drop(columns=leak_features)
    y = y.loc[X.index]
else:
    print("No leakage features detected")



X_current = X.copy()
y_current = y.copy()

results = []
min_features = 5
remove_per_step = 1
round_num = 0

param_candidates = [
    {'n_estimators': 50, 'max_depth': 5, 'max_features': 'sqrt'},
    {'n_estimators': 100, 'max_depth': 5, 'max_features': 'sqrt'},
    {'n_estimators': 100, 'max_depth': 7, 'max_features': 'sqrt'},
    {'n_estimators': 100, 'max_depth': 5, 'max_features': 'log2'},
    {'n_estimators': 150, 'max_depth': 5, 'max_features': 'sqrt'},
]

while X_current.shape[1] > min_features:
    round_num += 1
    print(f"\nRound {round_num}: Number of features = {X_current.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_current, y_current, test_size=0.2, random_state=42
    )

    best_auc = 0
    best_model = None
    best_params = None

    for params in param_candidates:
        model = RandomForestClassifier(random_state=42, **params)
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_prob)

        if auc_score > best_auc:
            best_auc = auc_score
            best_model = model
            best_params = params

    print(f"Round {round_num} Best Parameters: {best_params}, AUC: {best_auc:.4f}")

    y_pred = best_model.predict(X_test)
    acc_train = best_model.score(X_train, y_train)
    acc_test = accuracy_score(y_test, y_pred)

    print(f"Train Accuracy: {acc_train:.4f}, Test Accuracy: {acc_test:.4f}")

    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)[1]
    shap_mean = np.abs(shap_values).mean(axis=0)

    shap_df = pd.DataFrame({
        'feature': X_test.columns[:len(shap_mean)],
        'shap_value': shap_mean
    }).sort_values(by='shap_value', ascending=True)

    remove_features = shap_df.head(remove_per_step)['feature'].tolist()
    X_current = X_current.drop(columns=remove_features)

    results.append({
        'round': round_num,
        'n_features': X_current.shape[1],
        'removed': remove_features,
        'retained': X_current.columns.tolist(),
        'train_acc': acc_train,
        'test_acc': acc_test,
        'auc': best_auc,
        'best_params': best_params
    })


result_df = pd.DataFrame(results)

acc_changes = ["No Change"]
auc_changes = ["No Change"]

for i in range(1, len(result_df)):
    delta_test = result_df.loc[i, 'test_acc'] - result_df.loc[i - 1, 'test_acc']
    delta_auc = result_df.loc[i, 'auc'] - result_df.loc[i - 1, 'auc']

    if delta_test > 0.01:
        acc_changes.append(f"Increased ({result_df.loc[i-1, 'test_acc']:.3f} → {result_df.loc[i, 'test_acc']:.3f})")
    elif delta_test < -0.01:
        acc_changes.append(f"Decreased ({result_df.loc[i-1, 'test_acc']:.3f} → {result_df.loc[i, 'test_acc']:.3f})")
    else:
        acc_changes.append(f"Little Change ({result_df.loc[i-1, 'test_acc']:.3f} → {result_df.loc[i, 'test_acc']:.3f})")

    if delta_auc > 0.01:
        auc_changes.append("Increased")
    elif delta_auc < -0.01:
        auc_changes.append("Decreased")
    else:
        auc_changes.append("No Significant Change")

result_df['Test Accuracy Change'] = acc_changes
result_df['AUC Change'] = auc_changes


result_df['Removed Features'] = result_df['removed'].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x))
result_df['Best Parameters'] = result_df['best_params'].apply(lambda d: ', '.join(f"{k}={v}" for k, v in d.items()) if isinstance(d, dict) else str(d))


result_df.to_excel("shap.xlsx", index=False)



def plot_result_table(df):
    fig, ax = plt.subplots(figsize=(16, len(df)*0.6 + 1))
    ax.set_axis_off()
    table = Table(ax, bbox=[0, 0, 1, 1])

    col_labels = df.columns.tolist()
    cell_width = 1.0 / len(col_labels)
    cell_height = 1.0 / (len(df) + 1)

 
    for i, label in enumerate(col_labels):
        cell = table.add_cell(0, i, cell_width, cell_height, text=label, loc='center', facecolor='#40466e')
        cell.get_text().set_color('white')
        cell.get_text().set_fontweight('bold')


    for row in range(len(df)):
        for col in range(len(col_labels)):
            val = df.iloc[row, col]
            table.add_cell(row + 1, col, cell_width, cell_height, text=str(val), loc='center')

    ax.add_table(table)
    plt.title("Feature Selection and Performance Summary per Round", fontsize=16, fontweight='bold')
    plt.show()

plot_result_table(result_df)


plt.figure(figsize=(10, 5))
plt.plot(result_df['round'], result_df['train_acc'], marker='o', label='Train Accuracy')
plt.plot(result_df['round'], result_df['test_acc'], marker='o', label='Test Accuracy')
plt.plot(result_df['round'], result_df['auc'], marker='o', label='AUC Score', linestyle='--')
plt.xlabel("Round")
plt.ylabel("Score")
plt.title("Model Performance Trend per Round")
plt.legend()
plt.grid(True)
plt.show()


best_row = result_df.loc[result_df['auc'].idxmax()]
print("\nBest Round:")
print(best_row[['round', 'n_features', 'test_acc', 'auc', 'best_params']])
print(f"Retained Features:\n{best_row['retained']}")

X_best = X[best_row['retained']]
X_train, X_test, y_train, y_test = train_test_split(X_best, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42, **best_row['best_params'])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
train_acc = model.score(X_train, y_train)
test_acc = accuracy_score(y_test, y_pred)
print(f"\nFinal Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}")

cm = confusion_matrix(y_test, y_pred)
print(f"Final Model Confusion Matrix:\n{cm}")
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Final Model Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

print("X_test shape:", X_test.shape)
print("shap_vals shape:", shap_vals.shape)

shap.summary_plot(shap_vals, X_test, plot_type="bar")

y_prob = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], 'k--', label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()

print(f"AUC Score: {auc:.4f}")
