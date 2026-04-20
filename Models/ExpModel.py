import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from mamba_ssm import Mamba


class ISF(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        """
        x1, x2: [B, C]
        """
        concat = torch.cat([x1, x2], dim=-1)   # [B, 2C]
        alpha = self.gate(concat)              # [B, C], 每一维一个权重
        fused = alpha * x1 + (1 - alpha) * x2
        return fused

class ExpModel(nn.Module):
    def __init__(self, hidden_size, num_classes, conv_channels=256):
        super().__init__()

        # 两个分支后续模块
        self.branch1 = nn.Linear(hidden_size, hidden_size)
        self.branch2 = nn.Linear(hidden_size, hidden_size)

        # 双分支 Mamba
        self.mamba1 = Mamba(
            d_model=hidden_size,
            d_state=16,
            d_conv=4,
            expand=2
        )
        self.mamba2 = Mamba(
            d_model=hidden_size,
            d_state=16,
            d_conv=4,
            expand=2
        )

        # branch 1: Conv + ReLU + Conv + ReLU + Pooling
        self.conv1_1 = nn.Conv1d(in_channels=hidden_size, out_channels=conv_channels, kernel_size=3, padding=1)
        self.relu1_1 = nn.ReLU()
        self.conv1_2 = nn.Conv1d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=3, padding=1)
        self.relu1_2 = nn.ReLU()
        self.pool1 = nn.AdaptiveMaxPool1d(1)

        # branch 2: Conv + ReLU + Conv + ReLU + Pooling
        self.conv2_1 = nn.Conv1d(in_channels=hidden_size, out_channels=conv_channels, kernel_size=3, padding=1)
        self.relu2_1 = nn.ReLU()
        self.conv2_2 = nn.Conv1d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=3, padding=1)
        self.relu2_2 = nn.ReLU()
        self.pool2 = nn.AdaptiveMaxPool1d(1)

        # ISF Module for Feature Fusion
        self.fusion = ISF(conv_channels)

        # 最终分类器
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels, conv_channels // 2),
            nn.LayerNorm(conv_channels // 2),
            nn.ReLU(),
            nn.Linear(conv_channels // 2, num_classes)
        )


    def forward(self, x1, x2):

        # 1) 双分支编码
        z1 = self.branch1(x1)    # 分别处理
        z2 = self.branch2(x2)

        # 2) 双分支 Mamba
        seq1 = self.mamba1(z1)  # [B, L, H]
        seq2 = self.mamba2(z2)  # [B, L, H]

        # 3) Conv1d 需要 [B, C, L]
        seq1 = seq1.transpose(1, 2)  # [B, H, L]
        seq2 = seq2.transpose(1, 2)  # [B, H, L]

        # 4) branch1: Conv + ReLU + Conv + ReLU + Pooling
        seq1 = self.conv1_1(seq1)  # [B, C, L]
        seq1 = self.relu1_1(seq1)
        seq1 = self.conv1_2(seq1)  # [B, C, L]
        seq1 = self.relu1_2(seq1)
        seq1 = self.pool1(seq1)  # [B, C, 1]
        seq1 = seq1.squeeze(-1)  # [B, C]

        # 5) branch2: Conv + ReLU + Conv + ReLU + Pooling
        seq2 = self.conv2_1(seq2)
        seq2 = self.relu2_1(seq2)
        seq2 = self.conv2_2(seq2)
        seq2 = self.relu2_2(seq2)
        seq2 = self.pool2(seq2)  # [B, C, 1]
        seq2 = seq2.squeeze(-1)  # [B, C]

        # 6) fusion feature
        fusion_feature = self.fusion(seq1, seq2)

        logits = self.classifier(fusion_feature)

        return logits