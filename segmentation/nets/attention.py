"""
nets/attention.py — 注意力机制模块

包含:
    AttentionGate: 注意力门控 (Oktan et al. 2018)
"""
import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    """
    注意力门控 (Attention Gate) — Oktan et al. 2018
    抑制无关背景，增强裂纹/坑槽区域响应

    Args:
        F_g: 上采样特征的通道数
        F_l: 跳跃连接特征的通道数
        F_int: 中间特征的通道数（降维用）
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """前向传播

        Args:
            g: 上采样得到的特征（来自解码器）
            x: 跳跃连接特征（来自编码器）

        Returns:
            加权后的跳跃连接特征
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi
