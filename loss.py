import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        """
        Args:
            gamma (float): 聚焦参数。Gamma 越大，模型越关注难样本。默认 2.0。
            alpha (float/list): 类别权重。如果 Pre/Post 数量平衡，设为 None 即可。
            reduction (str): 'mean' 或 'sum'。
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)): self.alpha = torch.Tensor([alpha, 1-alpha])
        if isinstance(alpha, list): self.alpha = torch.Tensor(alpha)
        self.reduction = reduction

    def forward(self, input, target):
        # 1. 计算 Log Softmax
        logpt = F.log_softmax(input, dim=1)
        
        # 2. 获取对应真实标签的 log_prob
        pt = torch.exp(logpt)
        logpt = logpt.gather(1, target.view(-1, 1))
        pt = pt.gather(1, target.view(-1, 1))
        
        # 3. 处理 Alpha 权重 (如果有)
        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))
            logpt = logpt * at
        
        # 4. Focal Loss 公式: -1 * (1-pt)^gamma * log(pt)
        loss = -1 * (1 - pt)**self.gamma * logpt
        
        if self.reduction == 'mean': return loss.mean()
        if self.reduction == 'sum': return loss.sum()
        return loss