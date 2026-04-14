import torch
import os
import random
import numpy as np
from torch_geometric.data import Batch
from dataset import MOFFADataset
from model import JKDAT
from sklearn.model_selection import KFold
from collections import defaultdict
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def collect_results_for_plotting(model, val_dataset, device):
    """
    运行验证集，收集：真实标签、预测标签、模型提取的特征
    """
    model.eval()
    
    # 按文件分组 (和 validate_by_grouping 逻辑类似)
    run_groups = defaultdict(list)
    for data in val_dataset:
        r_id = data.run_id.item()
        run_groups[r_id].append(data)
        
    y_true_all = []
    y_pred_all = []
    features_all = [] # 存储受试者级别的特征
    
    with torch.no_grad():
        for r_id, graphs in run_groups.items():
            if len(graphs) == 0: continue
            
            # 获取真实标签
            true_label = graphs[0].y.item()
            
            # 拼成 Batch
            batch = Batch.from_data_list(graphs).to(device)
            
            # 获取输出 和 特征
            # 注意：这里的 feature 是 [切片数, 896]
            out, feature = model(batch.x, batch.edge_index, batch.batch, 
                                 edge_attr=batch.edge_attr, return_feature=True)
            preds = out.argmax(dim=1).cpu().numpy()
            
            # 投票决定预测结果
            num_post = np.sum(preds == 1)
            ratio = num_post / len(preds)
            pred_label = 1 if ratio > 0.5 else 0
            
            # 收集 标签
            y_true_all.append(true_label)
            y_pred_all.append(pred_label)
            
            # 收集 特征 (为了画 t-SNE，我们取所有切片特征的平均值作为这个文件的特征)
            # feature shape: [num_slices, 896] -> [1, 896]
            file_feature = torch.mean(feature, dim=0).cpu().numpy()
            features_all.append(file_feature)
            
    return y_true_all, y_pred_all, np.array(features_all)

# ==========================================
# 画图主函数
# ==========================================
def plot_results():
    print("\n>>> 开始生成分析图表...")
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 1. 加载数据集
    dataset = MOFFADataset(root="knn5_de_data")
    
    # 2. 我们选择效果最好的 Fold 2 来画 t-SNE，或者跑一遍所有 Fold 画混淆矩阵
    # 为了演示，这里我们加载 Fold 2 的模型
    target_fold = 2
    model_path = f'best_model_fold_{target_fold}.pth'
    
    if not os.path.exists(model_path):
        print(f"找不到 {model_path}，请先运行训练！")
        return

    # 3. 准备 Fold 2 的验证集数据 (需要重新获取 ID 划分)
    all_slice_ids = dataset.subject_id.numpy()
    unique_subjects = np.unique(all_slice_ids)
    unique_subjects.sort()
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    # 手动跳到第 2 折
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
        if fold + 1 == target_fold:
            val_subs = unique_subjects[val_idx]
            val_mask = torch.isin(dataset.subject_id, torch.tensor(val_subs))
            val_dataset = dataset[val_mask]
            break
            
    # 4. 加载模型
    model = JKDAT(num_node_features=dataset.num_features, 
                       hidden_channels=64, num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(model_path))
    
    # 5. 收集数据
    print(f"正在收集 Fold {target_fold} 的特征数据...")
    y_true, y_pred, features = collect_results_for_plotting(model, val_dataset, DEVICE)
    
    # ================= 画混淆矩阵 =================
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Pre', 'Post'], yticklabels=['Pre', 'Post'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix (Fold {target_fold})')
    plt.savefig(f'confusion_matrix_fold{target_fold}.png', dpi=300)
    print(f"混淆矩阵已保存: confusion_matrix_fold{target_fold}.png")
    
    # ================= 画 t-SNE =================
    print("正在计算 t-SNE ...")
    # 获取样本数量
    n_samples = features.shape[0]
    # 动态设置 perplexity，确保它小于样本总数 (通常取样本数的 1/3，且不超过 30)
    safe_perplexity = min(30, max(2, n_samples // 3))
    print(f"当前样本数: {n_samples}, 自动设置 t-SNE perplexity={safe_perplexity}")
    tsne = TSNE(n_components=2, random_state=42, perplexity=safe_perplexity, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(features)
    
    # 创建 DataFrame 方便画图
    df_tsne = pd.DataFrame(X_embedded, columns=['x', 'y'])
    df_tsne['Label'] = ['Pre' if y == 0 else 'Post' for y in y_true]
    df_tsne['Prediction'] = ['Correct' if t==p else 'Wrong' for t, p in zip(y_true, y_pred)]
    
    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=df_tsne, x='x', y='y', hue='Label', style='Label', 
                    palette={'Pre': '#1f77b4', 'Post': '#ff7f0e'}, s=100)
    plt.title(f't-SNE Visualization of JKDAT Features (Fold {target_fold})')
    plt.legend(title='State')
    plt.savefig(f'tsne_fold{target_fold}.png', dpi=300)
    print(f"t-SNE 图已保存: tsne_fold{target_fold}.png")

# 在 main 中调用
if __name__ == "__main__":
    # run_k_fold_training(k_folds=5) # 训练完后注释掉
    plot_results() # 运行画图