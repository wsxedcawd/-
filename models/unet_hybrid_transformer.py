# 文件：models/unet_hybrid_transformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import TransformerBottleneck

# 简化 CBAM 模块，减少计算开销
class CBAMBlock(nn.Module):
    def __init__(self, channel, reduction=8):  # 减少 reduction 因子
        super(CBAMBlock, self).__init__()
        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.pool_max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)  # 减小卷积核

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = self.pool_avg(x).view(b, c)
        max_pool = self.pool_max(x).view(b, c)
        channel_out = self.sigmoid(self.fc(avg_pool) + self.fc(max_pool)).view(b, c, 1, 1)
        x = x * channel_out
        spatial_out = self.sigmoid(self.conv_spatial(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))
        return x * spatial_out

class DoubleConvResidual(nn.Module):
    def __init__(self, in_channels, out_channels, use_ca=False):
        super(DoubleConvResidual, self).__init__()
        self.use_ca = use_ca
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        if use_ca:
            self.cbam = CBAMBlock(out_channels)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv(x)
        out += residual
        out = self.relu(out)
        if self.use_ca:
            out = self.cbam(out)
        return out

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, use_ca=True):
        super(Down, self).__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConvResidual(in_channels, out_channels, use_ca=use_ca)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, use_ca=True):
        super(Up, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConvResidual(in_channels + in_channels // 2, out_channels, use_ca=use_ca)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNetHybridTransformer(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, use_se=True, use_transformer=True):
        super(UNetHybridTransformer, self).__init__()
        self.use_se = use_se
        self.use_transformer = use_transformer

        # 减少通道数，逐步递增
        self.inc = DoubleConvResidual(in_channels, 32, use_ca=use_se)
        self.down1 = Down(32, 64, use_ca=use_se)
        self.down2 = Down(64, 128, use_ca=use_se)
        self.down3 = Down(128, 256, use_ca=use_se)  # 降至 256

        if use_transformer:
            self.bottleneck = TransformerBottleneck(in_dim=256, heads=2)  # 减少 heads
        else:
            self.bottleneck = DoubleConvResidual(256, 256, use_ca=use_se)

        self.up1 = Up(256, 128, use_ca=use_se)
        self.up2 = Up(128, 64, use_ca=use_se)
        self.up3 = Up(64, 32, use_ca=use_se)
        self.up4 = Up(32, 32, use_ca=use_se)
        self.outc = OutConv(32, out_channels)

        self.aux2 = nn.Conv2d(128, out_channels, 1)  # 调整辅助输出通道
        self.aux3 = nn.Conv2d(64, out_channels, 1)
        self.aux4 = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x6 = self.up1(x5, x4)
        x7 = self.up2(x6, x3)
        x8 = self.up3(x7, x2)
        x9 = self.up4(x8, x1)
        logits = self.outc(x9)

        aux2 = F.interpolate(self.aux2(x6), size=(x1.size(2), x1.size(3)), mode='bilinear', align_corners=True)
        aux3 = F.interpolate(self.aux3(x7), size=(x1.size(2), x1.size(3)), mode='bilinear', align_corners=True)
        aux4 = F.interpolate(self.aux4(x8), size=(x1.size(2), x1.size(3)), mode='bilinear', align_corners=True)

        return logits, aux2, aux3, aux4