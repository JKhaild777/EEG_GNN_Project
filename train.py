import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from dataset import MOFFADataset
from torch_geometric.nn import GCNConv, global_mean_pool

# 1. 引入 GAT
from model import GAT

# 1. 模型定义 (适配 5 个特征)
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels, num_classes):
        super(GCN, self).__init__()
        torch.manual_seed(12345)

        # 输入维度现在是 5
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

        # 加入 BatchNorm，这在 EEG 训练中非常重要！
        self.bn1 = torch.nn.BatchNorm1d(hidden_channels)
        self.bn2 = torch.nn.BatchNorm1d(hidden_channels)

        self.lin = torch.nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        # Layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)  # 归一化
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)  # Dropout 防止死记硬背

        # Layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)

        # Global Pooling
        x = global_mean_pool(x, batch)

        # Classifier
        x = self.lin(x)
        return x


# 2. 训练设置
dataset = MOFFADataset(root="pyg_data")

# 依然保持按时间/被试切分 (Subject Independent Split)
split_idx = int(len(dataset) * 0.8)
train_dataset = dataset[:split_idx]
test_dataset = dataset[split_idx:]

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)  # Batch size 调大点
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 自动获取特征数 (应该是 5)
# model = GCN(num_node_features=dataset.num_features,
#             hidden_channels=64,
#             num_classes=2).to(device)

# 2. 实例化 GAT 模型
# hidden_channels 可以设大一点，比如 64 或 128
model = GAT(num_node_features=dataset.num_features,
            hidden_channels=128,
            num_classes=2).to(device)

print(f"当前使用的模型: {model}")

# 3. 优化器设置 (关键！)
# weight_decay=1e-3: L2正则化，GAT参数多，必须加重惩罚防止过拟合
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss()

# 3. 训练函数
def train():
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()  # 计算梯度：算出每个参数该怎么调才能降低错误
        optimizer.step() # 更新参数：直接修改 model 里的权重数值
        total_loss += loss.item()
    return total_loss / len(train_loader)

# 4. 测试函数
def test(loader):
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        correct += int((pred == data.y).sum())
    return correct / len(loader.dataset)

# 5. 主循环
print("开始 GAT 训练...")
best_test_acc = 0.0
for epoch in range(1, 101):
    loss = train()
    train_acc = test(train_loader)
    test_acc = test(test_loader)
    # if epoch % 5 == 0:
    print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}')

