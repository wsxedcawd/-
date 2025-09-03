# 文件：train.py

import os
import time
import datetime
import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from torchvision import transforms

from models.unet_hybrid_transformer import UNetHybridTransformer
from dataset import CustomDataset
from utils import mse_loss, PSNR, save_checkpoint
import config

def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0

    for step, (images, heights) in enumerate(dataloader):
        images, heights = images.to(device), heights.to(device)

        optimizer.zero_grad()
        outputs, aux2, aux3, aux4 = model(images)

        # 调整辅助输出尺寸，确保与目标尺寸匹配
        aux2 = F.interpolate(aux2, size=heights.shape[2:], mode='bilinear', align_corners=True)
        aux3 = F.interpolate(aux3, size=heights.shape[2:], mode='bilinear', align_corners=True)
        aux4 = F.interpolate(aux4, size=heights.shape[2:], mode='bilinear', align_corners=True)

        # 主损失 + 辅助损失，添加梯度裁剪以提高稳定性
        loss_main = criterion(outputs, heights)
        loss_aux2 = criterion(aux2, heights)
        loss_aux3 = criterion(aux3, heights)
        loss_aux4 = criterion(aux4, heights)

        loss = loss_main + 0.3 * (loss_aux2 + loss_aux3 + loss_aux4)  # 降低辅助损失权重
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        optimizer.step()

        total_loss += loss.item()

        if step % 10 == 0:
            print(f"Epoch [{epoch}] Step [{step}/{len(dataloader)}] Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device, metric_fn):
    model.eval()
    total_loss = 0.0
    metric_fn.reset()

    with torch.no_grad():
        for images, heights in dataloader:
            images, heights = images.to(device), heights.to(device)
            outputs, _, _, _ = model(images)
            loss = criterion(outputs, heights)
            total_loss += loss.item()
            metric_fn.update(outputs, heights)

    avg_loss = total_loss / len(dataloader)
    avg_psnr = metric_fn.compute()
    return avg_loss, avg_psnr

def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # 调整 transform，增加数据增强
    transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),  # 数据增强
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),  # 自动归一化到 [0, 1]
        transforms.Normalize(mean=[0.5], std=[0.5])  # 单通道
    ])

    # 训练数据集
    train_dataset = CustomDataset(config.TRAIN_DIR, transform=transform, freq_perturb=config.FREQ_PERTURB)
    if len(train_dataset) == 0:
        raise ValueError(f"训练集 {config.TRAIN_DIR} 为空，请检查数据文件")

    # 验证数据集
    if os.path.exists(config.VAL_DIR):
        val_dataset = CustomDataset(config.VAL_DIR, transform=transform)
        if len(val_dataset) == 0:
            raise ValueError(f"验证集 {config.VAL_DIR} 为空，请检查数据文件")
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
    else:
        print("[WARNING] 验证集目录不存在，从训练集分割10%作为验证集")
        val_size = int(0.1 * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)

    # 模型初始化
    model = UNetHybridTransformer(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
        use_se=config.USE_CBAM,
        use_transformer=config.USE_TRANSFORMER
    ).to(device)

    # 优化器和损失函数
    criterion = mse_loss
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY * 10)  # 增加正则化
    metric = PSNR(max_val=255.0)  # 调整为实际像素范围

    # 学习率调度
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=1e-6) if config.USE_COSINE_LR else None

    print("[INFO] 开始训练...")
    start_time = time.time()
    best_psnr = 0.0
    early_stopping_patience = 10
    patience_counter = 0
    best_val_loss = float('inf')

    for epoch in range(1, config.EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, psnr = validate(model, val_loader, criterion, device, metric)

        print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | PSNR: {psnr:.4f}")

        # 保存最佳模型
        if psnr > best_psnr:
            best_psnr = psnr
            save_path = os.path.join(config.CHECKPOINT_DIR, f"unet_best.pth")
            save_checkpoint(model, optimizer, epoch, save_path)
            patience_counter = 0  # 重置耐心计数器
        else:
            patience_counter += 1

        # 早停
        if patience_counter >= early_stopping_patience:
            print(f"早停触发，验证 PSNR 未在 {early_stopping_patience} 个 epoch 内提升")
            break

        if scheduler:
            scheduler.step()

    total_time = time.time() - start_time
    print(f"训练完成，总耗时：{str(datetime.timedelta(seconds=int(total_time)))}")

if __name__ == "__main__":
    main()