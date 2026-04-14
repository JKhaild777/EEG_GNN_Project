import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.data import Batch
from sklearn.metrics import f1_score
from collections import defaultdict
import copy
from sklearn.model_selection import KFold

# ⚠️ 注意：这里导入你自己的数据集和模型类
from dataset import MOFFADataset
from model import JKDAT  # 如果你模型叫 JKDAT 就改成 JKDAT

# ================= 配置区 =================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGET_FOLD = 2  # 填入你跑分最高、最想分析的那一折 (比如 2)
MODEL_PATH = f'best_model_fold_{TARGET_FOLD}.pth' # 模型权重文件路径
DATA_ROOT = "knn5_de_data" # 你的数据集路径

# ⚠️ 极其重要：请替换为你做脑电实验时，设备上真实的 64 个通道排列顺序！
# 这里我随便写了一个标准的 10-20 系统排布作为占位符，你要改成你自己的！
# 严格对应 data.x 里面 64 个节点的真实名字
CHANNEL_NAMES = [
    'AF7', 'FP1', 'FPz', 'FP2', 'AF8', 'AF3', 'AFz', 'AF4', 'F7', 'F5', 
    'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 
    'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 
    'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 
    'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 
    'Pz', 'P2', 'P4', 'P6', 'P8', 'PO9', 'PO7', 'PO3', 'POz', 'PO4', 
    'PO8', 'PO10', 'O1', 'Oz'
]
# ==========================================

def evaluate_f1(model, val_dataset, device, perturb_type=None, perturb_idx=None):
    """
    极速、低内存占用的评估函数
    """
    model.eval()
    run_groups = defaultdict(list)
    for data in val_dataset:
        r_id = data.run_id.item()
        run_groups[r_id].append(data)
        
    y_true_all, y_pred_all = [], []
    
    with torch.no_grad():
        for r_id, graphs in run_groups.items():
            if len(graphs) == 0: continue
            true_label = graphs[0].y.item()
            
            # 【内存优化核心】：丢弃笨重的 copy.deepcopy
            # 直接生成 Batch 并送到 GPU，这会自动创建一个独立的显存副本
            batch = Batch.from_data_list(graphs).to(device)
            
            # 【开始搞破坏】(直接在显存副本上修改，不影响原始 CPU 数据)
            if perturb_type == 'feature':
                # 破坏频带 (0-4: Delta, Theta, Alpha, Beta, Gamma)
                idx_shuffle = torch.randperm(batch.x.size(0))
                batch.x[:, perturb_idx] = batch.x[idx_shuffle, perturb_idx]
                
            elif perturb_type == 'node':
                # 破坏某个特定电极 (0-63)
                num_nodes_per_graph = 64
                target_nodes = [i * num_nodes_per_graph + perturb_idx for i in range(batch.num_graphs)]
                batch.x[target_nodes, :] = 0.0 # 把这个电极的信号直接抹零（变成瞎子）

            # 正常预测
            out = model(batch.x, batch.edge_index, batch.batch, edge_attr=batch.edge_attr)
            preds = out.argmax(dim=1).cpu().numpy()
            
            # 投票决定
            ratio = np.sum(preds == 1) / len(preds)
            pred_label = 1 if ratio > 0.5 else 0
            
            y_true_all.append(true_label)
            y_pred_all.append(pred_label)
            
            # 【极度安全：手动释放显存，防止 OOM 累积】
            del batch
            del out
            del preds
            
    # 循环结束后，清空 PyTorch 的显存缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
            
    # 计算严格的 F1 分数
    return f1_score(y_true_all, y_pred_all, average='macro', zero_division=0)

def main():
    print(">>> 初始化数据和模型...")
    # 1. 加载数据集
    dataset = MOFFADataset(root=DATA_ROOT)
    
    # 2. 靠着 random_state=42，完美复刻当时 Fold 2 的验证集划分
    all_slice_ids = dataset.subject_id.numpy()
    unique_subjects = np.unique(all_slice_ids)
    unique_subjects.sort()
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    val_dataset = None
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
        if fold + 1 == TARGET_FOLD:
            val_subs = unique_subjects[val_idx]
            val_mask = torch.isin(dataset.subject_id, torch.tensor(val_subs))
            val_dataset = dataset[val_mask]
            print(f"✅ 成功提取 Fold {TARGET_FOLD} 验证集 (包含受试者: {val_subs})")
            break
            
    # 3. 初始化并加载模型权重
    # ⚠️ 注意：这里的 hidden_channels 等参数必须和你训练时一模一样！
    model = JKDAT(num_node_features=dataset.num_features, 
                  hidden_channels=32,   # 如果你训练时是 64，请改为 64
                  num_classes=2).to(DEVICE)
                  
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f"✅ 成功加载权重文件: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ 加载模型失败，请检查路径或模型参数大小是否匹配！错误: {e}")
        return

    # ================= 开始解剖黑盒 =================
    print("\n" + "="*50)
    print("🕵️ 开始拆解模型黑盒 (可解释性分析)...")
    
    # 获取基线成绩
    baseline_f1 = evaluate_f1(model, val_dataset, DEVICE)
    print(f"🌟 基线 F1-Score: {baseline_f1:.4f}")
    
    # --- 实验 A: 频带特征重要性 ---
    print("\n📊 [实验 A] 频带特征重要性分析...")
    bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    band_drops = []
    
    for i, band in enumerate(bands):
        perturbed_f1 = evaluate_f1(model, val_dataset, DEVICE, perturb_type='feature', perturb_idx=i)
        drop = baseline_f1 - perturbed_f1
        band_drops.append(drop)
        print(f"  - 遮挡 {band} 频带 -> F1 下降了: {drop:.4f} (当前F1: {perturbed_f1:.4f})")
        
    plt.figure(figsize=(6, 4))
    sns.barplot(x=bands, y=band_drops, palette="Reds")
    plt.title(f"Frequency Band Importance (Fold {TARGET_FOLD})")
    plt.ylabel("Drop in F1-Score")
    plt.savefig(f'interpret_bands_fold{TARGET_FOLD}.png', dpi=300)
    print(f"  👉 频带图已保存: interpret_bands_fold{TARGET_FOLD}.png")

    # --- 实验 B: 空间电极重要性 ---
    print("\n🧠 [实验 B] 空间电极重要性分析 (扫描全部 64 个电极)...")
    node_drops = []
    for ch_idx in range(64):
        perturbed_f1 = evaluate_f1(model, val_dataset, DEVICE, perturb_type='node', perturb_idx=ch_idx)
        drop = baseline_f1 - perturbed_f1
        node_drops.append(drop)
    
    # 找出最重要的前 5 个电极
    top_5_indices = np.argsort(node_drops)[-5:][::-1]
    
    print(f"\n🏆 模型最依赖的 Top 5 脑电极 (总共 64 个)：")
    for rank, idx in enumerate(top_5_indices):
        # 防呆设计：如果没提供真实名字，就打印索引
        name = CHANNEL_NAMES[idx] if idx < len(CHANNEL_NAMES) else f"未知电极{idx}"
        print(f"  Top {rank+1}: 电极 [{name}] (索引 {idx}) -> F1 暴跌了 {node_drops[idx]:.4f}")

if __name__ == "__main__":
    main()