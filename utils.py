# 文件：utils.py（回归任务）
import torch
import torch.nn as nn

def mse_loss(pred, target):
    """
    计算均方误差损失
    Args:
        pred (torch.Tensor): 预测值
        target (torch.Tensor): 目标值
    Returns:
        torch.Tensor: MSE 损失
    """
    return nn.functional.mse_loss(pred, target)

def dice_loss(pred, target, smooth=1e-6):
    """
    计算 Dice 损失（分割任务）
    Args:
        pred (torch.Tensor): 预测值
        target (torch.Tensor): 目标值
        smooth (float): 平滑因子
    Returns:
        torch.Tensor: Dice 损失
    """
    pred = torch.sigmoid(pred)
    pred = pred.contiguous().view(pred.size(0), -1)
    target = target.contiguous().view(target.size(0), -1)
    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()

class DiceCoefficient:
    def __init__(self):
        self.intersection = 0
        self.union = 0

    def update(self, pred, target):
        pred = (torch.sigmoid(pred) > 0.5).float()
        pred = pred.contiguous().view(pred.size(0), -1)
        target = target.contiguous().view(target.size(0), -1)
        self.intersection += (pred * target).sum().item()
        self.union += pred.sum().item() + target.sum().item()

    def compute(self):
        if self.union == 0:
            return 0.0
        return 2 * self.intersection / self.union

    def reset(self):
        self.intersection = 0
        self.union = 0

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    }, path)
    print(f"[INFO] 模型已保存：{path}")

class PSNR:
    def __init__(self, max_val=255.0):
        self.max_val = max_val

    def update(self, pred, target):
        mse = torch.mean((pred - target) ** 2)
        self.psnr = 10 * torch.log10(self.max_val ** 2 / mse) if mse > 0 else float('inf')

    def compute(self):
        return self.psnr

    def reset(self):
        self.psnr = 0.0