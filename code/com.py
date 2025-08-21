import pandas as pd
import numpy as np
import shap
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report, 
                             confusion_matrix, RocCurveDisplay, precision_score, recall_score, f1_score)
from sklearn.ensemble import RandomForestClassifier
from pyTsetlinMachine.tm import MultiClassTsetlinMachine
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# 中文字体设置
from matplotlib import rcParams
rcParams['font.family'] = 'SimHei'
rcParams['axes.unicode_minus'] = False
sns.set(style="whitegrid")

# ==================== 数据加载 ====================
df = pd.read_csv("/mnt/c/Users/15045/Desktop/shap/Wilson_disease_dataset.csv")

if df["Is_Wilson_Disease"].dtype == 'object':
    df["Is_Wilson_Disease"] = df["Is_Wilson_Disease"].map({"No": 0, "Yes": 1})

y = df["Is_Wilson_Disease"].astype(int)
X = df.drop(columns=["Is_Wilson_Disease"])

# Label Encode
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.median(), inplace=True)

# ==================== 划分训练测试集 ====================
X_train_all, X_test_all, y_train_all, y_test_all = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==================== 特征选择 ====================
rf_features = ['Kayser-Fleischer Rings', 'Neurological Symptoms Score', 'Psychiatric Symptoms', 
               'Cognitive Function Score', 'Family History', 'ATB7B Gene Mutation', 'Region', 
               'Socioeconomic Status', 'Alcohol Use', 'BMI']
tm_features = ['ATB7B Gene Mutation', 'Kayser-Fleischer Rings', 'Alcohol Use']

# ==================== Random Forest ====================
rf_params = {'n_estimators': 100, 'max_depth': 7, 'max_features': 'sqrt'}
start_time = time.time()
rf = RandomForestClassifier(random_state=42, **rf_params)
rf.fit(X_train_all[rf_features], y_train_all)
rf_time = time.time() - start_time

y_pred_rf = rf.predict(X_test_all[rf_features])
y_prob_rf = rf.predict_proba(X_test_all[rf_features])[:, 1]

# ==================== Tsetlin Machine ====================
tm_params = {'clauses': 10, 'T': 5, 's': 3.9}
X_train_tm = (X_train_all[tm_features] > X_train_all[tm_features].median()).astype(np.uint32)
X_test_tm = (X_test_all[tm_features] > X_train_all[tm_features].median()).astype(np.uint32)

start_time = time.time()
tm = MultiClassTsetlinMachine(
    number_of_clauses=tm_params["clauses"],
    T=tm_params["T"],
    s=tm_params["s"]
)
tm.fit(X_train_tm.values, y_train_all.values, epochs=100)
tm_time = time.time() - start_time

y_pred_tm = tm.predict(X_test_tm.values)

# ==================== 模型评估 ====================
def evaluate_model(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob if y_prob is not None else y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return acc, auc, precision, recall, f1, cm

acc_rf, auc_rf, precision_rf, recall_rf, f1_rf, cm_rf = evaluate_model(y_test_all, y_pred_rf, y_prob_rf)
acc_tm, auc_tm, precision_tm, recall_tm, f1_tm, cm_tm = evaluate_model(y_test_all, y_pred_tm)

# ==================== 输出对比表格 ====================
comparison = pd.DataFrame([
    {
        "Model": "Tsetlin Machine",
        "Accuracy": round(acc_tm, 4),
        "AUC": round(auc_tm, 4),
        "Precision": round(precision_tm, 4),
        "Recall": round(recall_tm, 4),
        "F1 Score": round(f1_tm, 4),
        "Feature Count": len(tm_features),
        "Feature Names": ", ".join(tm_features),
        "Train Time(s)": round(tm_time, 2)
    },
    {
        "Model": "Random Forest",
        "Accuracy": round(acc_rf, 4),
        "AUC": round(auc_rf, 4),
        "Precision": round(precision_rf, 4),
        "Recall": round(recall_rf, 4),
        "F1 Score": round(f1_rf, 4),
        "Feature Count": len(rf_features),
        "Feature Names": ", ".join(rf_features),
        "Train Time(s)": round(rf_time, 2)
    }
])

comparison["Time Proportion(%)"] = round(100 * comparison["Train Time(s)"] / comparison["Train Time(s)"].sum(), 2)

print("\n=== Final Model Comparison ===")
print(comparison)

# ==================== 保存 Excel ====================
output_file = "final_model_comparison_with_time.xlsx"
try:
    comparison.to_excel(output_file, index=False)
    print(f"Comparison saved to: {output_file}")
except PermissionError:
    print(f"Permission denied: Close '{output_file}' if it's open and try again.")

# ==================== 柱状图对比 ====================
metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "Train Time(s)"]
data = comparison.set_index("Model")[metrics].T

plt.figure(figsize=(10,6))
data.plot(kind='bar')
plt.title("Model Performance and Training Time Comparison")
plt.ylabel("Score / Time (s)")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# # ==================== SHAP 可解释性（RF） ====================
# explainer = shap.TreeExplainer(rf)
# shap_values = explainer.shap_values(X_test_all[rf_features])

# shap.summary_plot(shap_values[1], X_test_all[rf_features], plot_type="bar")

# # ==================== Tsetlin Machine 特征使用频率 ====================
# n_features = len(tm_features)
# n_literals = n_features * 2
# feature_usage = np.zeros(n_features)
# for class_idx in range(tm.number_of_classes):
#     for clause_idx in range(tm.number_of_clauses):
#         for literal_idx in range(n_literals):
#             if tm.ta_action(class_idx, clause_idx, literal_idx):
#                 feature_usage[literal_idx % n_features] += 1

# usage_df = pd.DataFrame({'Feature': tm_features, 'Usage': feature_usage})
# usage_df.sort_values('Usage', ascending=False, inplace=True)
# print("\nTsetlin Machine Feature Usage Frequency:\n", usage_df)


# # ==================== SHAP for Random Forest ====================
# explainer = shap.TreeExplainer(rf)
# shap_values = explainer.shap_values(X_test_rf)
# # shap_values[1] -> 正类
# rf_feature_importance = np.abs(shap_values[1]).mean(axis=0)
# rf_feature_importance_percent = 100 * rf_feature_importance / rf_feature_importance.sum()

# # ==================== Tsetlin Machine Feature Importance ====================
# feature_counts = np.zeros(len(tm_features))
# n_classes = len(np.unique(y_train_all))
# n_clauses_total = tm_params["clauses"]
# n_clauses_per_class = n_clauses_total // n_classes
# n_features = len(tm_features)

# for c in range(n_classes):
#     start = c * n_clauses_per_class
#     end = (c + 1) * n_clauses_per_class
#     for i in range(start, end):
#         for j in range(n_features):
#             if tm.ta_action(i, j, 1) or tm.ta_action(i, j, 0):
#                 feature_counts[j] += 1

# tm_feature_importance_percent = 100 * feature_counts / feature_counts.sum()

# # ==================== 特征重要性柱状图对比 ====================
# plt.figure(figsize=(10,5))
# x = np.arange(len(tm_features))
# width = 0.35

# plt.bar(x - width/2, tm_feature_importance_percent, width, label='Tsetlin Machine')
# plt.bar(x + width/2, rf_feature_importance_percent[:len(tm_features)], width, label='Random Forest (SHAP)')
# plt.xticks(x, tm_features)
# plt.ylabel("Feature Importance (%)")
# plt.title("Feature Importance Comparison: TM vs RF")
# plt.legend()
# plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()
# print("\n=== Tsetlin Machine Learned Clauses (safe mode) ===")

# n_classes = len(np.unique(y_train_all))
# n_clauses_total = tm.number_of_clauses  # ✅ 直接从模型对象取
# n_features = len(tm_features)

# for c in range(n_classes):
#     print(f"\nClass {c} clauses:")
#     start = c * (n_clauses_total // n_classes)
#     end = (c + 1) * (n_clauses_total // n_classes)
#     for i in range(start, end):
#         literals = []
#         for j in range(n_features):
#             try:
#                 if tm.ta_action(i, j, 1):
#                     literals.append(f"{tm_features[j]}")
#                 if tm.ta_action(i, j, 0):
#                     literals.append(f"NOT {tm_features[j]}")
#             except Exception:
#                 # 跳过崩溃的子句
#                 continue
#         if literals:
#             print(f"  Clause {i - start}: {' AND '.join(literals)}")


