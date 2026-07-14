# -*- coding: utf-8 -*-
"""
TTT Head: Masked Token Prediction 自监督任务.

作用位置: Decoder Transformer 编码器的输出 (hidden_size 维度).
原理: 在 Decoder 的 Transformer 编码器输出上做 masked prediction,
     这样 SSL loss 的梯度可以流经 LoRA 参数 (注入在 Decoder attention 层).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class TTTHead(nn.Module):
    """
    自监督预测头: 对 Decoder 中间表征做 masked token prediction.

    架构:
      decoder_hidden (B, N, hidden_size) → mask → MLP → predict masked tokens
      Loss = MSE(predicted, original) 仅计算被 mask 的 token

    关键: 作用在 Decoder Transformer 输出上 (而非 z'),
          使得 L_ssl 的梯度可以反向传播到 LoRA 参数.
    """

    def __init__(self, hidden_size: int = 512, predict_dim: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.predict_dim = predict_dim

        # 可学习的 [MASK] embedding (与 hidden_size 同维)
        self.mask_embedding = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)

        # 2-layer MLP predictor
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, predict_dim),
            nn.GELU(),
            nn.Linear(predict_dim, hidden_size),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        mask_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: (B, N, hidden_size) Decoder 中间表征
            mask_ratio: mask 比例

        Returns:
            loss: 标量, MSE loss (仅 masked token)
            mask: (B, N) bool tensor, True 表示被 mask 的位置
        """
        B, N, D = hidden.shape

        # 生成随机 mask
        num_mask = max(1, int(N * mask_ratio))
        rand = torch.rand(B, N, device=hidden.device)
        mask = torch.zeros(B, N, dtype=torch.bool, device=hidden.device)
        _, indices = rand.topk(num_mask, dim=1)
        mask.scatter_(1, indices, True)  # (B, N)

        # 保存原始值
        h_original = hidden.clone()

        # 用 [MASK] embedding 替换被 mask 的 token
        mask_emb_full = self.mask_embedding.expand(B, N, D)
        mask_expanded = mask.unsqueeze(-1).expand(B, N, D)
        h_masked = torch.where(mask_expanded, mask_emb_full, hidden)

        # MLP 预测
        h_pred = self.predictor(h_masked)  # (B, N, D)

        # 仅计算被 mask 位置的 loss
        h_pred_masked = h_pred[mask]        # (num_mask * B, D)
        h_orig_masked = h_original[mask]    # (num_mask * B, D)
        loss = F.mse_loss(h_pred_masked, h_orig_masked)

        return loss, mask

    @torch.no_grad()
    def compute_ssl_loss(self, hidden: torch.Tensor, mask_ratio: float = 0.5) -> float:
        """仅计算 SSL loss (不产生梯度), 用于漂移检测."""
        loss, _ = self.forward(hidden, mask_ratio)
        return loss.item()
