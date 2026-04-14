import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import random
import numpy as np
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from sklearn.model_selection import KFold
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from run_baseline_eegnet import SimpleEEGNet
from dataset import MOFFADataset

# ================= 配置区 =================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"正在使用设备：{DEVICE}")
DATA_ROOT = "knn5_de_data" # 请确保这里是你的数据集路径


# 极速验证函数 (按 run_id 投票)
# ==========================================
def validate_by_grouping(model, val_dataset, device):
    model.eval()
    run_groups = defaultdict(list)

    for data in val_dataset:
        r_id = data.run_id.item()
        run_groups[r_id].append(data)
        
    if len(run_groups) == 0: 
        return 0.0, 0.0, 0.0, 0.0

    y_true_list = []
    y_pred_list = []

    with torch.no_grad():
        for r_id, graphs in run_groups.items():
            if len(graphs) == 0: continue
            
            true_label = graphs[0].y.item()
            batch = Batch.from_data_list(graphs).to(device)
            
            # 【核心变形】：把 PyG 的图张量 [Batch*64, 5] 捏成 CNN 要的 [Batch, 64, 5]
            batch_size = batch.num_graphs
            cnn_input = batch.x.view(batch_size, 64, 5)
            
            # 喂给 EEGNet (不需要 edge_index)
            out = model(cnn_input)
            preds = out.argmax(dim=1).cpu().numpy()
            
            # 投票逻辑
            num_post = np.sum(preds == 1)
            ratio = num_post / len(preds)
            pred_label = 1 if ratio > 0.5 else 0
            
            y_true_list.append(true_label)
            y_pred_list.append(pred_label)
            
    acc = accuracy_score(y_true_list, y_pred_list)
    prec = precision_score(y_true_list, y_pred_list, average='macro', zero_division=0)
    rec = recall_score(y_true_list, y_pred_list, average='macro', zero_division=0)
    f1 = f1_score(y_true_list, y_pred_list, average='macro', zero_division=0)
    
    return acc, prec, rec, f1


# ==========================================
# 3. K-Fold 训练主循环
# ==========================================
def run_k_fold_training(k_folds=5):
    print(f"\n>>> 开始 {k_folds} 折交叉验证 (Baseline: EEGNet)...")

    dataset = MOFFADataset(root=DATA_ROOT)
    all_slice_ids = dataset.subject_id.numpy()
    unique_subjects = np.unique(all_slice_ids)
    unique_subjects.sort()

    print(f"检测到 {len(unique_subjects)} 位受试者: {unique_subjects}")

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    fold_accs, fold_f1s, fold_precs, fold_recs = [], [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
        fold_num = fold + 1
        print(f"\n" + "=" * 50)
        print(f"   正在进行第 {fold_num} / {k_folds} 折训练 (EEGNet)")
        print("=" * 50)

        train_subs = unique_subjects[train_idx]
        val_subs = unique_subjects[val_idx]

        train_mask = torch.isin(dataset.subject_id, torch.tensor(train_subs))
        val_mask = torch.isin(dataset.subject_id, torch.tensor(val_subs))

        train_dataset = dataset[train_mask]
        val_dataset = dataset[val_mask]

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

        # --- 动态计算 Loss 权重 ---
        all_train_labels = torch.cat([data.y for data in train_dataset])
        class_counts = torch.bincount(all_train_labels)
        total_samples = len(all_train_labels)
        num_classes = len(class_counts)
        dynamic_weights = total_samples / (num_classes * class_counts.float())
        dynamic_weights = dynamic_weights.to(DEVICE)
        print(f"自动计算 Loss 权重: Pre={dynamic_weights[0]:.4f}, Post={dynamic_weights[1]:.4f}")

        # --- 初始化 EEGNet ---
        model = SimpleEEGNet(num_electrodes=64, num_features=5, num_classes=2).to(DEVICE)
        
        # 提示：CNN 相比 GNN 不那么容易爆炸，所以学习率可以稍微大一点点 (这里给 5e-4)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
        criterion = torch.nn.CrossEntropyLoss(weight=dynamic_weights, label_smoothing=0.1)

        best_fold_f1 = 0.0
        best_fold_acc = 0.0
        best_fold_prec = 0.0
        best_fold_rec = 0.0
        fold_model_path = f'best_eegnet_fold_{fold_num}.pth' # 换个名字保存

        for epoch in range(1, 61):
            model.train()
            total_loss = 0
            for data in train_loader:
                data = data.to(DEVICE)
                optimizer.zero_grad()
                
                # 【核心变形】：把 PyG 的 [Batch*64, 5] 变成 [Batch, 64, 5]
                batch_size = data.num_graphs
                cnn_input = data.x.view(batch_size, 64, 5)
                
                out = model(cnn_input)
                loss = criterion(out, data.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            
            # 验证期末考试
            current_acc, current_prec, current_rec, current_f1 = validate_by_grouping(model, val_dataset, DEVICE)
            
            print(f'Fold {fold_num} | Epoch: {epoch:03d} | Loss: {avg_loss:.4f} | '
                  f'Acc: {current_acc:.2%} | F1: {current_f1:.4f} | Prec: {current_prec:.4f} | Rec: {current_rec:.4f}')

            # 以 F1 作为最高保存准则
            if current_f1 > best_fold_f1:
                best_fold_f1 = current_f1
                best_fold_acc = current_acc
                best_fold_prec = current_prec
                best_fold_rec = current_rec
                torch.save(model.state_dict(), fold_model_path)
                print(f"   >>> Fold {fold_num} 新高分! F1: {best_fold_f1:.4f} (Acc: {best_fold_acc:.2%})")

        print(f"--- 第 {fold_num} 折结束，最佳 F1: {best_fold_f1:.4f} ---")
        fold_f1s.append(best_fold_f1)
        fold_accs.append(best_fold_acc)
        fold_precs.append(best_fold_prec)
        fold_recs.append(best_fold_rec)

    # --- 最终专业报告 ---
    print("\n" + "#" * 60)
    print("【EEGNet Baseline 最终交叉验证报告】")
    print("#" * 60)
    for i in range(k_folds):
        print(f"Fold {i + 1}: F1: {fold_f1s[i]:.4f} | Acc: {fold_accs[i]:.2%} | Prec: {fold_precs[i]:.4f} | Rec: {fold_recs[i]:.4f}")
    print("-" * 60)
    print(f"平均 F1-Score: {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    print(f"平均 Accuracy: {np.mean(fold_accs):.2%} ± {np.std(fold_accs):.2%}")
    print(f"平均 Precision:{np.mean(fold_precs):.4f} ± {np.std(fold_precs):.4f}")
    print(f"平均 Recall:   {np.mean(fold_recs):.4f} ± {np.std(fold_recs):.4f}")
    print("#" * 60)

def seed_everything(seed=42):
    random.seed(seed) 
    os.environ['PYTHONHASHSEED'] = str(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed) 
    torch.cuda.manual_seed(seed) 
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False 

if __name__ == "__main__":
    seed_everything(42)
    run_k_fold_training(k_folds=5)