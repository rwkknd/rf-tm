import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from pyTsetlinMachine.tm import MultiClassTsetlinMachine

sns.set(style='whitegrid', font_scale=1.1)

# === 函数：决策树检测泄露特征 ===
def detect_leak_features_by_tree(X, y, auc_threshold=0.9, min_auc_count=2):
    leak_features = []
    for col in X.columns:
        aucs = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for train_idx, test_idx in skf.split(X, y):
            model = DecisionTreeClassifier(max_depth=1, random_state=42)
            model.fit(X.iloc[train_idx][[col]], y.iloc[train_idx])
            try:
                prob = model.predict_proba(X.iloc[test_idx][[col]])[:, 1]
                auc = roc_auc_score(y.iloc[test_idx], prob)
            except:
                auc = 0.5
            aucs.append(auc)
        if sum([a > auc_threshold for a in aucs]) >= min_auc_count:
            leak_features.append(col)
    return leak_features

# === 1. 数据加载与编码 ===
df = pd.read_csv("/mnt/c/Users/15045/Desktop/shap/Wilson_disease_dataset.csv")
df.drop(['Name'], axis=1, inplace=True)
df['Is_Wilson_Disease'] = LabelEncoder().fit_transform(df['Is_Wilson_Disease'])

X = df.drop("Is_Wilson_Disease", axis=1)
y = df["Is_Wilson_Disease"]

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = LabelEncoder().fit_transform(X[col])

X = X.dropna()
y = y.loc[X.index]

# === 2. 决策树剔除泄露特征 ===
tree_leak_feats = detect_leak_features_by_tree(X, y)
if tree_leak_feats:
    print("Decision tree detected leak features:", tree_leak_feats)
    X = X.drop(columns=tree_leak_feats)
    y = y.loc[X.index]

# === 3. 互信息剔除泄露特征 ===
mi = mutual_info_classif(X, y)
mi_series = pd.Series(mi, index=X.columns)
mi_leaks = mi_series[mi_series > 0.8].index.tolist()
if mi_leaks:
    print("Mutual info detected leak features:", mi_leaks)
    X = X.drop(columns=mi_leaks)
    y = y.loc[X.index]

# === 4. 二值化 ===
median_vals = np.median(X, axis=0)
X_bin = (X > median_vals).astype(int)
X_current = X_bin.copy()
y_current = y.loc[X_current.index]

# === 5. Tsetlin 参数初始化 ===
best_auc = 0
best_model = None
best_features = X_current.columns
round_num = 0
s = 3.9
T_values = range(10, 21, 5)
clauses_values = range(100, 201, 50)
all_results = []

# === 6. Tsetlin 训练函数（新增训练准确率返回）===
def train_tm_and_evaluate(X_train, y_train, X_test, y_test, T, s, number_of_clauses):
    X_train_np = X_train.values.astype(np.uint32)
    X_test_np = X_test.values.astype(np.uint32)
    tm = MultiClassTsetlinMachine(number_of_clauses=number_of_clauses, T=T, s=s)
    tm.fit(X_train_np, y_train, epochs=100)
    y_pred_test = tm.predict(X_test_np)
    y_pred_train = tm.predict(X_train_np)
    try:
        auc = roc_auc_score(y_test, y_pred_test)
    except Exception:
        auc = 0.5
    acc_test = accuracy_score(y_test, y_pred_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    cm = confusion_matrix(y_test, y_pred_test)

    n_features = X_train.shape[1]
    n_literals = n_features * 2
    feature_usage = np.zeros(n_features)
    for class_idx in range(tm.number_of_classes):
        for clause_idx in range(tm.number_of_clauses):
            for literal_idx in range(n_literals):
                if tm.ta_action(class_idx, clause_idx, literal_idx):
                    feature_usage[literal_idx % n_features] += 1
    return acc_train, acc_test, auc, cm, feature_usage, tm

# === 7. 主循环 ===
usage_threshold_multiplier = 1

while True:
    if X_current.shape[1] == 0:
        print("No features left to train, stopping.")
        break

    round_num += 1
    print(f"\n=== Round {round_num} ===")
    results = []
    n_current_features = X_current.shape[1]  # 记录本轮初始特征数

    # 训练所有参数组合
    for T in T_values:
        for clauses in clauses_values:
            print(f"Training with T={T}, clauses={clauses}, s={s}")
            X_train_cur, X_test_cur, y_train_cur, y_test_cur = train_test_split(
                X_current, y_current, test_size=0.2, random_state=42)
            acc_train, acc_test, auc, cm, feature_usage, tm = train_tm_and_evaluate(
                X_train_cur, y_train_cur, X_test_cur, y_test_cur, T, s, clauses)
            print(f"Train Acc={acc_train:.4f} Test Acc={acc_test:.4f} AUC={auc:.4f}")
            result = {
                'Round': round_num,
                'T': T,
                'Clauses': clauses,
                'Train_Accuracy': acc_train,
                'Test_Accuracy': acc_test,
                'AUC': auc,
                'cm': cm,
                'feature_usage': feature_usage,
                'model': tm,
                'Current_Feature_Count': n_current_features  # 记录训练时特征数
            }
            results.append(result)
            all_results.append(result)

    # 选择本轮最佳模型
    results = sorted(results, key=lambda x: x['AUC'], reverse=True)
    best_res = results[0]
    print(f"Best AUC this round: {best_res['AUC']:.4f} (T={best_res['T']}, clauses={best_res['Clauses']})")

    usage = best_res['feature_usage']

    num_features = len(usage)
    num_to_remove = max(1, int(num_features * 0.40))

    low_usage_features_idx = np.argsort(usage)[:num_to_remove]
    low_usage_features_names = X_current.columns[low_usage_features_idx].tolist()

    print(f"Removing lowest 30% features: {low_usage_features_names}")

    # 确定保留特征
    filtered_features = [f for f in X_current.columns if f not in low_usage_features_names]

    if len(filtered_features) == 0:
       print("No features left after removal, stopping...")
       best_auc = best_res['AUC']
       best_model = best_res['model']
       best_features = filtered_features
       break

    # 统一更新特征集，添加删除保留信息
    next_round_feature_count = len(filtered_features)
    for res in results:
        res['Removed_Features'] = low_usage_features_names
        res['Removed_Feature_Usage'] = usage[low_usage_features_idx].astype(int).tolist()
        res['Num_Features_Removed'] = len(low_usage_features_names)
        res['Remaining_Feature_Count'] = next_round_feature_count

    X_current = X_current[filtered_features]
    best_auc = best_res['AUC']
    best_model = best_res['model']
    best_features = filtered_features

# === 8. 最佳模型结果输出 ===
print("\n=== Best Model Confusion Matrix ===")
print(best_res['cm'])

print("\n=== Best Model Top 10 Clauses ===")
n_features = len(best_features)
n_literals = n_features * 2
for clause_idx in range(min(10, best_model.number_of_clauses)):
    terms = []
    for literal_idx in range(n_literals):
        if best_model.ta_action(1, clause_idx, literal_idx):
            feature_idx = literal_idx % n_features
            sign = "" if literal_idx < n_features else "¬"
            terms.append(f"{sign}{best_features[feature_idx]}")
    print(f"Clause {clause_idx}: {' ∧ '.join(terms)}")

print(f"\n✅ Best AUC achieved: {best_auc:.4f}")
print(f"✅ Remaining features: {list(best_features)}")

# === 9. 绘制所有训练点准确率与AUC变化趋势 ===
all_results_df = pd.DataFrame(all_results)
all_results_df = all_results_df.reset_index(drop=True)
all_results_df['Train_ID'] = all_results_df.index + 1

plt.figure(figsize=(12, 6))
plt.plot(all_results_df['Train_ID'], all_results_df['Test_Accuracy'], marker='o', label='Test Accuracy')
plt.plot(all_results_df['Train_ID'], all_results_df['AUC'], marker='s', label='AUC')
plt.title("Test Accuracy and AUC Over All Training Runs")
plt.xlabel("Training Run (All parameter combos)")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_auc_trend.png")
plt.show()

# === 10. 生成自定义总结表格 ===
# === 10. 生成包含所有训练结果的总结表格（含变化率） ===

summary_data = []

# 记录每轮删除和保留特征，方便对应填入所有训练结果
removed_features_per_round = {}
retained_features_per_round = {}

# 先遍历all_results确定每轮的removed和retained特征（轮次内相同）
for res in all_results:
    rnd = res['Round']
    if rnd not in removed_features_per_round:
        removed_features_per_round[rnd] = res.get('Removed_Features', [])
    if rnd not in retained_features_per_round:
        removed = removed_features_per_round[rnd]
        retained = [f for f in X_current.columns if f not in removed]
        retained_features_per_round[rnd] = retained

# 计算变化率，变化率是与上一条记录比较
prev_test_acc = None
prev_auc = None

for i, res in enumerate(all_results):
    rnd = res['Round']
    removed = removed_features_per_round.get(rnd, [])
    retained = retained_features_per_round.get(rnd, [])

    test_acc = res['Test_Accuracy']
    auc = res['AUC']

    if prev_test_acc is None:
        test_acc_change = 0
    else:
        test_acc_change = (test_acc - prev_test_acc) / prev_test_acc * 100 if prev_test_acc != 0 else 0

    if prev_auc is None:
        auc_change = 0
    else:
        auc_change = (auc - prev_auc) / prev_auc * 100 if prev_auc != 0 else 0

    prev_test_acc = test_acc
    prev_auc = auc

    summary_data.append({
        'round': rnd,
        'n_features': res['Current_Feature_Count'],
        'removed': ','.join(removed) if removed else '',
        'retained': ','.join(retained) if retained else '',
        'train_acc': res['Train_Accuracy'],
        'test_acc': test_acc,
        'auc': auc,
        'Test Accuracy Change (%)': test_acc_change,
        'AUC Change (%)': auc_change,
        'Best Parameters': f"Clauses={res['Clauses']}, T={res['T']}"
    })

summary_df = pd.DataFrame(summary_data)

print("\n=== All Training Results Summary ===")
print(summary_df)

summary_df.to_excel("tsetlin.xlsx", index=False)
print("tsetlin.xlsx")


# === 11. 最终特征使用频率可视化 ===
usage = best_res['feature_usage']
feature_names = X_current.columns
usage_df = pd.DataFrame({'Feature': feature_names, 'Usage': usage}).sort_values('Usage', ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x='Feature', y='Usage', data=usage_df.head(20))
plt.title("Top 20 Feature Usage Frequency (Final Round)")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("final_feature_usage.png")
plt.show()
