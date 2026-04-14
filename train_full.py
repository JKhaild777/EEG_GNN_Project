import torch
import os
import random
import numpy as np
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from sklearn.model_selection import LeaveOneOut
from dataset import MOFFADataset
from model import JKDAT
from sklearn.model_selection import KFold
from collections import defaultdict
from loss import FocalLoss
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
# 过滤掉特定的 UserWarning
warnings.filterwarnings("ignore", message=".*torch-scatter.*")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(f"正在使用设备: {DEVICE}")
BEST_MODEL_PATH = 'best_gat_model.pth'
DATA_ROOT = "/home/dataset/tms/data"


def preload_validation_data(file_paths):
    """
    预加载验证集数据到内存中，避免训练时重复读取硬盘和做信号处理
    """
    print(f"正在预加载 {len(file_paths)} 个验证集文件到内存 ...")
    val_cache = []

    for fpath in file_paths:
        # 1. 确定标签
        true_label = 0 if "pre" in os.path.basename(fpath) else 1

        # 2. 读取和预处理 (同 Dataset)
        try:
            raw = MOFFADataset.read_raw_file(fpath)
            clean, fs = MOFFADataset.preprocess_signal(raw)
        except:
            continue

        # 3. 切片并建图
        file_graphs = []  # 存放属于这个文件的所有切片图
        window_size = 512;
        stride = 512
        for start in range(0, clean.shape[1] - window_size, stride):
            end = start + window_size
            segment = clean[:, start:end]
            if np.max(np.abs(segment)) > 150: continue

            data = MOFFADataset.create_graph_data(segment, fs)
            if data: file_graphs.append(data)

        if file_graphs:
            # 存入缓存: (真实标签, 图列表)
            val_cache.append((true_label, file_graphs))

    print("预加载完成！")
    return val_cache


def validate_from_cache(model, val_cache, device):
    """
    从内存缓存中进行快速验证
    """
    model.eval()
    correct = 0
    total = len(val_cache)

    with torch.no_grad():  # 验证时不计算梯度，省显存和时间
        for true_label, graph_list in val_cache:
            # 1. 直接把预处理好的图列表拼成 Batch
            # 这一步非常快，因为数据已经在内存里了
            batch = Batch.from_data_list(graph_list).to(device)

            # 2. 预测
            out = model(batch.x, batch.edge_index, batch.batch)
            preds = out.argmax(dim=1).cpu().numpy()

            # 3. 投票
            post_ratio = np.sum(preds == 1) / len(preds)
            pred_label = 1 if post_ratio > 0.5 else 0

            if pred_label == true_label:
                correct += 1

    return correct / total

def validate_by_grouping(model, val_dataset, device):
    """
    极速验证：直接使用内存里的切片数据，按 run_id 分组投票
    Accuracy (准确率): 总体猜对了多少。
    Precision (精确率): 模型猜是 Post 的里面，有多少真的是 Post（衡量模型是不是在瞎报警）。
    Recall (召回率 / 灵敏度): 真实的 Post 里面，模型找出来多少（衡量模型有没有漏诊）。
    F1-Score (F1分数): Precision 和 Recall 的调和平均数。这是衡量不平衡数据集最权威的终极指标！
    """
    model.eval()
    
    # 1. 将切片按 run_id 分组
    # 结构: { run_id: [data1, data2, ...] }
    run_groups = defaultdict(list)
    
    # 将 dataset 里的数据搬运到分组字典里
    # 注意：这里并没有发生复杂的计算，只是指针归类
    for data in val_dataset:
        r_id = data.run_id.item()
        run_groups[r_id].append(data)
        
    total_runs = len(run_groups)
    
    if total_runs == 0: return 0.0
    
    y_true_list = []
    y_pred_list = []
    # 2. 对每个文件(run)进行投票
    with torch.no_grad():
        for r_id, graphs in run_groups.items():
            # 这里的 graphs 就是这个文件切出来的所有切片
            if len(graphs) == 0: continue
            
            # 获取真实标签 (随便取一个切片的 y 即可，因为同一个文件 y 一样)
            true_label = graphs[0].y.item()
            
            # 拼成 Batch 一次性预测
            batch = Batch.from_data_list(graphs).to(device)
            out = model(batch.x, batch.edge_index, batch.batch, edge_attr=batch.edge_attr)
            # preds = out.argmax(dim=1).cpu().numpy()
            prob = torch.softmax(out, dim=1)[:, 1]  # 每个切片属于 post 的概率  概率平均
            mean_prob = prob.mean().item()
            # 投票
            # num_post = np.sum(preds == 1)
            # ratio = num_post / len(preds)
            pred_label = 1 if mean_prob > 0.5 else 0
            # pred_label = 1 if ratio > 0.5 else 0
            
            #把真实答案和模型预测的答案记录下来
            y_true_list.append(true_label)
            y_pred_list.append(pred_label)
    acc = accuracy_score(y_true_list, y_pred_list)
    prec = precision_score(y_true_list, y_pred_list, average='macro', zero_division=0)
    rec = recall_score(y_true_list, y_pred_list, average='macro', zero_division=0)
    f1 = f1_score(y_true_list, y_pred_list, average='macro', zero_division=0)
                
    return acc, prec, rec, f1 


def get_test_file_paths_by_ids(root_path, target_ids):
    """
    把 ID 变成硬盘上的文件路径
    """
    import glob
    target_files = []

    # 变成集合查找更快
    target_set = set(target_ids)

    subjects = sorted(glob.glob(os.path.join(root_path, "sub-*")))
    if len(subjects) == 0:
        print(f"在 {root_path} 下没找到 sub-* 文件夹！")
    
    for sub_path in subjects:
        # 解析文件夹名字里的 ID (sub-01 -> 1)
        try:
            sid = int(os.path.basename(sub_path).split('-')[1])
        except:
            continue

        # 如果这个人在目标名单里，就收录他的文件
        if sid in target_set:
            sessions = sorted(glob.glob(os.path.join(sub_path, "ses-*")))
            for ses in sessions:
                mats = sorted(glob.glob(os.path.join(ses, "*.mat")))
                for f in mats:
                    fname = os.path.basename(f)
                    if ('rest' in fname and 'run' in fname) and ('pre' in fname or 'post' in fname):
                        target_files.append(f)
        # print(f"DEBUG: 总共找到符合条件的文件数: {len(target_files)}")
    return target_files

def run_k_fold_training(k_folds):
    # 1. 拿 ID
    # 2. kf.split(ID) 循环
    # 3. 调用 get_test_file_paths_by_ids 拿路径
    # 4. 训练
    # 5. 调用 validate_subject_level 验证
    print(f"\n>>>开始{k_folds}折交叉验证...")

    # 1. 加载数据集
    dataset = MOFFADataset(root="knn5_de_data")

    # 2. 获取所有受试者 ID
    all_slice_ids = dataset.subject_id.numpy()
    unique_subjects = np.unique(all_slice_ids)
    unique_subjects.sort()

    print(f"检测到 {len(unique_subjects)} 位受试者: {unique_subjects}")

    # # 3. 初始化 LOSO 分割器
    # loo = LeaveOneOut()
    
    # fold_results = []

    # # split(unique_subjects) 会自动生成 24 次划分
    # for fold, (train_idx_idx, val_idx_idx) in enumerate(loo.split(unique_subjects)):
    #     fold_num = fold + 1
    #     # A. 确定这一折的 训练人 vs 验证人
    #     train_subs = unique_subjects[train_idx_idx]
    #     val_subs = unique_subjects[val_idx_idx]
    #     # val_subs 里面现在只有 1 个人
    #     print(f"\n=== Round {fold_num}/{len(unique_subjects)}: Testing Subject {val_subs[0]} ===")

    # 3. 初始化 KFold 分割器
    # shuffle=True 打乱受试者顺序，random_state 固定种子保证可复现
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    # 用于记录每一折的最佳准确率
    fold_accs = []
    fold_f1s = []
    fold_precs = []
    fold_recs = []

    for fold, (train_idx_idx, val_idx_idx) in enumerate(kf.split(unique_subjects)):
        fold_num = fold + 1
        print(f"\n" + "=" * 40)
        print(f"   正在进行第 {fold_num} / {k_folds} 折训练")
        print("=" * 40)

        # A. 确定这一折的 训练人 vs 验证人
        train_subs = unique_subjects[train_idx_idx]
        val_subs = unique_subjects[val_idx_idx]
        print(f"Train Subjects ({len(train_subs)}): {train_subs}")
        print(f"Val Subjects   ({len(val_subs)}): {val_subs}")

        # B. 切分 Dataset
        train_mask = torch.isin(dataset.subject_id, torch.tensor(train_subs))
        val_mask = torch.isin(dataset.subject_id, torch.tensor(val_subs))

        # 这里的 val_dataset 仅用于 loss 观察，真正的验证用文件投票
        train_dataset = dataset[train_mask]
        val_dataset = dataset[val_mask]

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,num_workers=2,pin_memory=True)

        run_to_label = {}

        for data in train_dataset:
            rid = data.run_id.item()
            y = data.y.item()
            run_to_label[rid] = y   # 同一个 run 重复出现，只保留一次

        run_labels = torch.tensor(list(run_to_label.values()), dtype=torch.long)
        class_counts = torch.bincount(run_labels)
        total_samples = len(run_labels)
        num_classes = len(class_counts)
        dynamic_weights = total_samples / (num_classes * class_counts.float())
        dynamic_weights = dynamic_weights.to(DEVICE)
        print(f"   自动计算出的 Loss 权重为: Pre={dynamic_weights[0]:.4f}, Post={dynamic_weights[1]:.4f}")
        # ======================================================================

        # D. 初始化模型
        model = JKDAT(num_node_features=dataset.num_features,
                    hidden_channels=32,
                    num_classes=2).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-6)
        criterion = torch.nn.CrossEntropyLoss(weight=dynamic_weights)
        # criterion = FocalLoss(gamma=2.0, alpha=alpha_list) 
        # E. 训练循环
        best_fold_f1 = 0.0
        best_fold_acc = 0.0
        best_fold_prec = 0.0
        best_fold_rec = 0.0
        fold_model_path = f'best_model_fold_{fold_num}.pth'

        for epoch in range(1, 61):
            model.train()
            total_loss = 0
            for data in train_loader:
                data = data.to(DEVICE)
                optimizer.zero_grad()
                out = model(data.x, data.edge_index, data.batch,edge_attr=data.edge_attr)
                loss = criterion(out, data.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            # scheduler.step()
            current_acc, current_prec, current_rec, current_f1 = validate_by_grouping(model, val_dataset, DEVICE)
            print(f'Fold {fold_num} | Epoch: {epoch:03d} | Loss: {avg_loss:.4f} | '
              f'Acc: {current_acc:.2%} | F1: {current_f1:.4f} | Prec: {current_prec:.4f} | Rec: {current_rec:.4f}')
 
            # if current_acc > best_fold_acc:
            #     best_fold_acc = current_acc
            #     torch.save(model.state_dict(), fold_model_path)
            #     print(f"   >>> Fold {fold_num} 新高分: {best_fold_acc:.2%}")

            if current_f1 > best_fold_f1:  # 注意这里要提前定义好 best_fold_f1 = 0.0
                best_fold_f1 = current_f1
                best_fold_acc = current_acc
                best_fold_prec = current_prec
                best_fold_rec = current_rec
                torch.save(model.state_dict(), fold_model_path)
                print(f"   >>> Fold {fold_num} 新高分! F1: {best_fold_f1:.4f} (Acc: {best_fold_acc:.2%})")

        print(f"--- 第 {fold_num} 折结束，最佳 F1: {best_fold_f1:.4f} (Acc: {best_fold_acc:.2%}) ---")
    
        # 存入列表
        fold_f1s.append(best_fold_f1)
        fold_accs.append(best_fold_acc)
        fold_precs.append(best_fold_prec)
        fold_recs.append(best_fold_rec)

    print("\n" + "#" * 60)
    print("【K-Fold 交叉验证最终报告】")
    print("#" * 60)

    for i in range(k_folds):
        print(f"Fold {i + 1}: F1: {fold_f1s[i]:.4f} | Acc: {fold_accs[i]:.2%} | Prec: {fold_precs[i]:.4f} | Rec: {fold_recs[i]:.4f}")

    print("-" * 60)
    print(f"平均 F1-Score: {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    print(f"平均 Accuracy: {np.mean(fold_accs):.2%} ± {np.std(fold_accs):.2%}")
    print(f"平均 Precision:{np.mean(fold_precs):.4f} ± {np.std(fold_precs):.4f}")
    print(f"平均 Recall:   {np.mean(fold_recs):.4f} ± {np.std(fold_recs):.4f}")
    print("#" * 60)


# ==========================================
# 辅助：详细推理函数 (用于最终展示)
# ==========================================
def predict_whole_file_detail(file_path):
    """
    和 validate_subject_level 逻辑一样，但会打印详细信息
    """
    model = JKDAT(num_node_features=7, hidden_channels=32, num_classes=2).to(DEVICE)
    try:
        model.load_state_dict(torch.load(BEST_MODEL_PATH))
    except:
        print("未找到模型文件，请先训练。")
        return

    model.eval()
    print(f"\n正在分析: {os.path.basename(file_path)}")

    # 1. 调用 Dataset 工具
    try:
        raw = MOFFADataset.read_raw_file(file_path)
        clean, fs = MOFFADataset.preprocess_signal(raw)
    except Exception as e:
        print(f"处理失败: {e}")
        return

    # 2. 切片建图
    data_list = []
    window_size = 512
    stride = 256
    for start in range(0, clean.shape[1] - window_size, stride):
        end = start + window_size
        segment = clean[:, start:end]
        if np.max(np.abs(segment)) > 150: continue

        # 调用 Dataset 工具
        data = MOFFADataset.create_graph_data(segment, fs)
        if data: data_list.append(data)

    if not data_list: return

    # 3. 预测
    batch = Batch.from_data_list(data_list).to(DEVICE)
    with torch.no_grad():
        out = model(batch.x, batch.edge_index, batch.batch, edge_attr=batch.edge_attr)
        preds = out.argmax(dim=1).cpu().numpy()

    # 4. 结果
    post_ratio = np.sum(preds == 1) / len(preds)
    final = "POST" if post_ratio > 0.5 else "PRE"
    true_label = "PRE" if "pre" in os.path.basename(file_path) else "POST"

    print(f"  - 真实: {true_label}")
    print(f"  - 预测: {final} (Post占比: {post_ratio:.1%})")
    print(f"  - 结论: {'✅ 正确' if final == true_label else '❌ 错误'}")


def seed_everything(seed=42):
    random.seed(seed)                            # Python 原生随机
    os.environ['PYTHONHASHSEED'] = str(seed)     # 环境变量
    np.random.seed(seed)                         # Numpy (管数据划分)
    torch.manual_seed(seed)                      # PyTorch CPU (管权重初始化)
    torch.cuda.manual_seed(seed)                 # PyTorch GPU 
    torch.cuda.manual_seed_all(seed)             # 多 GPU
    torch.backends.cudnn.deterministic = True    # 牺牲一点速度换取结果一致
    torch.backends.cudnn.benchmark = False       # 避免算法自动优化带来的随机性

# 主程序
# ==========================================
if __name__ == "__main__":
    seed_everything(42)
    run_k_fold_training(k_folds=5)