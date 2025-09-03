# 文件：models/attention.py

import torch
import torch.nn as nn

class SEBlock(nn.Module):
    """
    通道注意力模块（Squeeze-and-Excitation Block）
    """
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class CBAMBlock(nn.Module):
    """
    卷积块注意力模块（CBAM）：通道和空间注意力
    """
    def __init__(self, channel, reduction=16):
        super(CBAMBlock, self).__init__()
        # 通道注意力
        self.pool_avg = nn.AdaptiveAvgPool2d(1)
        self.pool_max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        # 通道注意力
        avg_pool = self.pool_avg(x).view(b, c)
        max_pool = self.pool_max(x).view(b, c)
        avg_out = self.fc(avg_pool).view(b, c, 1, 1)
        max_out = self.fc(max_pool).view(b, c, 1, 1)
        channel_out = self.sigmoid(avg_out + max_out)
        x = x * channel_out
        # 空间注意力
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        spatial_concat = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_out = self.sigmoid(self.conv_spatial(spatial_concat))
        x = x * spatial_out
        return x