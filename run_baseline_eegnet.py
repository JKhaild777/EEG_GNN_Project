import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 极其经典的 EEGNet 核心架构 (适配你的 DE 特征)
# ==========================================
class SimpleEEGNet(nn.Module):
    def __init__(self, num_electrodes=64, num_features=5, num_classes=2):
        super(SimpleEEGNet, self).__init__()
        # 你的输入类似于一张高度为 64，宽度为 5 的单通道小图片
        
        # 1. 空间卷积 (整合不同电极的信息)
        self.conv1 = nn.Conv2d(1, 16, (num_electrodes, 1), padding=0)
        self.bn1 = nn.BatchNorm2d(16)
        
        # 2. 深度/特征卷积 (整合5个频带的信息)
        self.conv2 = nn.Conv2d(16, 32, (1, 3), padding=(0, 1))
        self.bn2 = nn.BatchNorm2d(32)
        
        # 池化层
        self.pool = nn.AvgPool2d((1, 2))
        
        # 计算全连接层的输入大小
        # 高度 64 经过 conv1 后变成 1；宽度 5 经过池化后变成 2
        linear_in = 32 * 1 * 2 
        
        self.fc = nn.Linear(linear_in, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # x 原始形状: [Batch, 64, 5]
        # 扩充一个通道维度: [Batch, 1, 64, 5]
        x = x.unsqueeze(1) 
        
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        out = self.fc(x)
        return out


# 提示：你完全可以复制你之前跑 JK-GAT 的 train.py 文件！
# 只需要把下面两处改掉即可：

# 1. 替换模型初始化
# model = SimpleEEGNet(num_electrodes=64, num_features=5, num_classes=2).to(DEVICE)

# 2. 替换前向传播时的参数 (EEGNet不需要 edge_index)
# out = model(batch.x.view(-1, 64, 5))