import numpy as np
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import KFold, GridSearchCV
import warnings
import os
import random
import torch

# 忽略一些 sklearn 的收敛警告
warnings.filterwarnings("ignore")

# 导入你的数据集
from dataset import MOFFADataset

def extract_flat_features(dataset):
    """把 PyG 的图数据集，压平为二维矩阵 (样本数, 320)"""
    X_all, y_all, subject_ids = [], [], []
    for data in dataset:
        flat_x = data.x.view(-1).numpy()
        X_all.append(flat_x)
        y_all.append(data.y.item())
        subject_ids.append(data.subject_id.item())
    return np.array(X_all), np.array(y_all), np.array(subject_ids)

def run_ml_baselines():
    print(">>> 正在加载数据集并压平特征...")
    dataset = MOFFADataset(root="knn5_de_data")
    X, y, sub_ids = extract_flat_features(dataset)
    
    unique_subs = np.unique(sub_ids)
    unique_subs.sort()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # === 为 SVM 准备 4 个指标的空列表 ===
    svm_accs, svm_f1s, svm_precs, svm_recs = [], [], [], []
    # === 为 RF 准备 4 个指标的空列表 ===
    rf_accs, rf_f1s, rf_precs, rf_recs = [], [], [], []
    
    # 自动调参的网格字典 (让电脑自己去试哪个参数最好)
    svm_param_grid = {'C': [0.001, 0.01, 0.1, 1, 10]} # 惩罚系数
    rf_param_grid = {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]} # 树的数量和深度
    
    print("\n" + "="*60)
    print("开始 5 折交叉验证 + 自动调参最优状态 (SVM & RF)")
    print("="*60)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subs)):
        train_subs = unique_subs[train_idx]
        val_subs = unique_subs[val_idx]
        
        train_mask = np.isin(sub_ids, train_subs)
        val_mask = np.isin(sub_ids, val_subs)
        
        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        
        # ---------------------------------------------------------
        # 1. 训练 SVM (带自动调参)
        # ---------------------------------------------------------
        print(f"  [{fold+1}/5] 正在为 SVM 寻找最强参数并训练...")
        base_svm = LinearSVC(class_weight='balanced', random_state=42, max_iter=2000)
        # GridSearchCV 会在内部自动选出 F1 最高的参数 C
        grid_svm = GridSearchCV(base_svm, svm_param_grid, cv=3, scoring='f1_macro', n_jobs=-1)
        grid_svm.fit(X_train, y_train)
        
        y_pred_svm = grid_svm.predict(X_val)
        
        # 计算 4 大指标
        svm_accs.append(accuracy_score(y_val, y_pred_svm))
        svm_f1s.append(f1_score(y_val, y_pred_svm, average='macro', zero_division=0))
        svm_precs.append(precision_score(y_val, y_pred_svm, average='macro', zero_division=0))
        svm_recs.append(recall_score(y_val, y_pred_svm, average='macro', zero_division=0))
        
        # ---------------------------------------------------------
        # 2. 训练 随机森林 (带自动调参)
        # ---------------------------------------------------------
        print(f"  [{fold+1}/5] 正在为 Random Forest 寻找最强参数并训练...")
        base_rf = RandomForestClassifier(class_weight='balanced', random_state=42)
        grid_rf = GridSearchCV(base_rf, rf_param_grid, cv=3, scoring='f1_macro', n_jobs=-1)
        grid_rf.fit(X_train, y_train)
        
        y_pred_rf = grid_rf.predict(X_val)
        
        # 计算 4 大指标
        rf_accs.append(accuracy_score(y_val, y_pred_rf))
        rf_f1s.append(f1_score(y_val, y_pred_rf, average='macro', zero_division=0))
        rf_precs.append(precision_score(y_val, y_pred_rf, average='macro', zero_division=0))
        rf_recs.append(recall_score(y_val, y_pred_rf, average='macro', zero_division=0))
        
        print(f"  Fold {fold+1} 完毕 | SVM 最优 C: {grid_svm.best_params_['C']} | RF 最优参数: {grid_rf.best_params_}")
        print(f"     -> SVM F1: {svm_f1s[-1]:.4f} | RF F1: {rf_f1s[-1]:.4f}")

    # =========================================================
    # 打印最终极其专业的综合报告
    # =========================================================
    print("\n" + "#" * 60)
    print("【SVM & RF 自动调参版 最终交叉验证报告】")
    print("#" * 60)
    print(f"【Linear SVM (Tuned)】")
    print(f"平均 F1-Score: {np.mean(svm_f1s):.4f} ± {np.std(svm_f1s):.4f}")
    print(f"平均 Accuracy: {np.mean(svm_accs):.2%} ± {np.std(svm_accs):.2%}")
    print(f"平均 Precision:{np.mean(svm_precs):.4f} ± {np.std(svm_precs):.4f}")
    print(f"平均 Recall:   {np.mean(svm_recs):.4f} ± {np.std(svm_recs):.4f}")
    
    print("-" * 60)
    print(f"【Random Forest (Tuned)】")
    print(f"平均 F1-Score: {np.mean(rf_f1s):.4f} ± {np.std(rf_f1s):.4f}")
    print(f"平均 Accuracy: {np.mean(rf_accs):.2%} ± {np.std(rf_accs):.2%}")
    print(f"平均 Precision:{np.mean(rf_precs):.4f} ± {np.std(rf_precs):.4f}")
    print(f"平均 Recall:   {np.mean(rf_recs):.4f} ± {np.std(rf_recs):.4f}")
    print("#" * 60)

if __name__ == "__main__":
    run_ml_baselines()