import torch

# 1. 加载文件 (记得加 weights_only=False)
path = r"D:\program\EEG_GNN_Project\pyg_data\processed\moffa_clean_graphs.pt"
try:
    data_tuple = torch.load(path, weights_only=False)
except Exception:
    # 兼容旧版 pytorch
    data_tuple = torch.load(path)

# 2. 拆包
big_data, slices = data_tuple

print("="*40)
print("     揭秘 .pt 文件内部结构")
print("="*40)

# --- 查看超级巨图 ---
print(f"【Big Data Object】(所有样本拼接在一起):")
print(f"  - 整体类型: {type(big_data)}")
print(f"  - 节点特征 (x) 形状: {big_data.x.shape}")
print(f"    (解释: 42458个图 * 64个节点 ≈ {big_data.x.shape[0]} 行)")
print(f"  - 边索引 (edge_index) 形状: {big_data.edge_index.shape}")
print(f"  - 标签 (y) 形状: {big_data.y.shape}")

# --- 查看切片索引 ---
print("\n【Slices Dictionary】(切割指南):")
print(f"  - x 的切片索引数量: {len(slices['x'])}")
print(f"  - 前 5 个切点: {slices['x'][:5]}")
print(f"    (这意味着第1个图取0-64行，第2个图取64-128行...)")

print("="*40)