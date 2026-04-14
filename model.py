import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, Sequential, ReLU, Dropout
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool, JumpingKnowledge

class JKDAT(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels=32, num_classes=2):
        super(JKDAT, self).__init__()
        torch.manual_seed(12345)
        edge_dim = 1 

        # ================= GAT 主干 =================
        # Layer 1 (输出: hidden_channels×heads)
        self.conv1 = GATv2Conv(num_node_features, hidden_channels, heads=8, concat=True, edge_dim=edge_dim) 
        self.bn1 = BatchNorm1d(hidden_channels * 8)
        # 残差投影 1
        self.skip1 = Linear(num_node_features, hidden_channels * 8)

        # Layer 2 (输出: 128)
        self.conv2 = GATv2Conv(hidden_channels * 8, hidden_channels, heads=4, concat=True, edge_dim=edge_dim)
        self.bn2 = BatchNorm1d(hidden_channels * 4)
        # 残差投影 2
        self.skip2 = Linear(hidden_channels * 8, hidden_channels * 4)

        # Layer 3 (输出: 64)
        self.conv3 = GATv2Conv(hidden_channels * 4, hidden_channels, heads=1, concat=False, edge_dim=edge_dim) 
        self.bn3 = BatchNorm1d(hidden_channels)
        # 残差投影 3
        self.skip3 = Linear(hidden_channels * 4, hidden_channels)

        # ================= 结构融合 =================
        self.jk = JumpingKnowledge(mode='cat')

        # ================= 分类头 (MLP) =================
        # 计算 JK 输出的总维度: 256 + 128 + 64 = 448
        jk_dim = (hidden_channels * 8) + (hidden_channels * 4) + (hidden_channels * 1)
        
        # 因为我们要用 Mean + Max 两种池化，所以最终输入维度是 JK_dim * 2 = 896
        input_dim = jk_dim * 2
        
        # 这是一个 2层的 MLP，比单层 Linear 强
        self.classifier = Sequential(
            Linear(input_dim, 256),
            BatchNorm1d(256),
            ReLU(),
            Dropout(p=0.3),
            Linear(256, num_classes)
        )

    def forward(self, x, edge_index, batch, edge_attr=None, return_feature=False):
        
        # --- Block 1 ---
        identity = self.skip1(x)
        x1 = self.conv1(x, edge_index, edge_attr=edge_attr) 
        x1 = self.bn1(x1)
        x1 = F.elu(x1 + identity) # 加上残差
        x1 = F.dropout(x1, p=0.5, training=self.training)

        # --- Block 2 ---
        identity = self.skip2(x1)
        x2 = self.conv2(x1, edge_index, edge_attr=edge_attr) 
        x2 = self.bn2(x2)
        x2 = F.elu(x2 + identity) # 加上残差
        x2 = F.dropout(x2, p=0.3, training=self.training)

        # --- Block 3 ---
        identity = self.skip3(x2)
        x3 = self.conv3(x2, edge_index, edge_attr=edge_attr) 
        x3 = self.bn3(x3)
        x3 = F.elu(x3 + identity) # 加上残差
        
        # --- Jumping Knowledge ---
        # 形状: [Num_nodes, 448]
        x_jk = self.jk([x1, x2, x3])

        # --- Dual Pooling (双通道池化) ---
        # 1. 平均池化 (捕捉背景信息) -> [Batch, 448]
        x_mean = global_mean_pool(x_jk, batch)
        # 2. 最大池化 (捕捉显著特征/异常波) -> [Batch, 448]
        x_max = global_max_pool(x_jk, batch)
        
        # 拼接 -> [Batch, 896]
        x_final = torch.cat([x_mean, x_max], dim=1)

        # --- MLP Classifier ---
        out = self.classifier(x_final)
        if return_feature:
            return out, x_final  # 返回特征
        return out