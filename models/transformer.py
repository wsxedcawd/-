# 文件：transformer.py

import torch
import torch.nn as nn

class TransformerBottleneck(nn.Module):
    def __init__(self, in_dim, heads=2, dim_feedforward=512, dropout=0.1):
        super(TransformerBottleneck, self).__init__()
        self.flatten = nn.Flatten(2)
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = nn.MultiheadAttention(embed_dim=in_dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(in_dim)
        self.ffn = nn.Sequential(
            nn.Linear(in_dim, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, in_dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_ = self.flatten(x).permute(0, 2, 1)  # (B, H*W, C)
        x_norm = self.norm1(x_)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_res = x_ + attn_out  # 残差连接
        x_norm2 = self.norm2(x_res)
        ffn_out = self.ffn(x_norm2)
        x_out = x_res + ffn_out  # 残差连接
        x_out = x_out.permute(0, 2, 1).view(b, c, h, w)  # (B, C, H, W)
        return x_out