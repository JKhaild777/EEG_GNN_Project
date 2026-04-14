import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
from sklearn.model_selection import KFold
from torch_geometric.data import Batch
from collections import defaultdict

# 引入你的配置
from dataset import MOFFADataset
from model import JKDAT
from train_full import DATA_ROOT, DEVICE

def collect_all_folds_data():
    print(">>> 开始收集所有 5 折的数据...")
    
    # 1. 准备环境
    dataset = MOFFADataset(root="knn5_de_data")
    all_slice_ids = dataset.subject_id.numpy()
    unique_subjects = np.unique(all_slice_ids)
    unique_subjects.sort()
    
    # 保证和训练时一模一样的切分
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # 存储所有的真实标签和预测结果
    global_y_true = []
    global_y_pred = []
    global_features = [] # 存储所有文件的特征
    global_labels = []   # 存储对应的标签 (用于 t-SNE 颜色)
    
    # 2. 循环 5 折
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
        fold_num = fold + 1
        print(f"\nProcessing Fold {fold_num}...")
        
        # A. 获取这一折的验证集
        val_subs = unique_subjects[val_idx]
        val_mask = torch.isin(dataset.subject_id, torch.tensor(val_subs))
        val_dataset = dataset[val_mask]
        
        # B. 加载对应折的模型
        model_path = f'best_model_fold_{fold_num}.pth'
        if not os.path.exists(model_path):
            print(f"⚠️ 警告: 找不到 {model_path}，跳过此折。")
            continue
            
        model = JKDAT(num_node_features=dataset.num_features, 
                           hidden_channels=64, num_classes=2).to(DEVICE)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # C. 按文件分组预测 (Voting)
        run_groups = defaultdict(list)
        for data in val_dataset:
            r_id = data.run_id.item()
            run_groups[r_id].append(data)
            
        with torch.no_grad():
            for r_id, graphs in run_groups.items():
                if len(graphs) == 0: continue
                
                true_label = graphs[0].y.item()
                batch = Batch.from_data_list(graphs).to(DEVICE)
                
                # 获取特征和输出
                out, feature = model(batch.x, batch.edge_index, batch.batch, 
                                     edge_attr=batch.edge_attr, return_feature=True)
                preds = out.argmax(dim=1).cpu().numpy()
                
                # 投票
                post_ratio = np.sum(preds == 1) / len(preds)
                pred_label = 1 if post_ratio > 0.5 else 0
                
                # 存入全局列表
                global_y_true.append(true_label)
                global_y_pred.append(pred_label)
                
                # 存特征 (取文件平均特征用于 t-SNE)
                # feature: [num_slices, 896] -> [1, 896]
                file_feat = torch.mean(feature, dim=0).cpu().numpy()
                global_features.append(file_feat)
                global_labels.append(true_label)

    return global_y_true, global_y_pred, np.array(global_features), np.array(global_labels)

def plot_global_results():
    y_true, y_pred, features, labels = collect_all_folds_data()
    
    # ================= 1. 汇总混淆矩阵 =================
    print("\n正在绘制汇总混淆矩阵...")
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Pre', 'Post'], yticklabels=['Pre', 'Post'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix (Aggregated 5-Folds)')
    plt.savefig('confusion_matrix_global.png', dpi=300)
    print("已保存: confusion_matrix_global.png")
    
    print("\n汇总分类报告:")
    print(classification_report(y_true, y_pred, target_names=['Pre', 'Post']))
    
    # ================= 2. 汇总 t-SNE =================
    print("\n正在计算全局 t-SNE...")
    # perplexity 调大一点，因为点变多了
    tsne = TSNE(n_components=2, random_state=42, perplexity=40, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(features)
    
    df_tsne = pd.DataFrame(X_embedded, columns=['x', 'y'])
    df_tsne['State'] = ['Pre' if l == 0 else 'Post' for l in labels]
    
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=df_tsne, x='x', y='y', hue='State', style='State', 
                    palette={'Pre': '#1f77b4', 'Post': '#ff7f0e'}, s=80, alpha=0.8)
    plt.title('t-SNE Visualization (All 24 Subjects)')
    plt.savefig('tsne_global.png', dpi=300)
    print("已保存: tsne_global.png")

if __name__ == "__main__":
    plot_global_results()