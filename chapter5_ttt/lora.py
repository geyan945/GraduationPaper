# -*- coding: utf-8 -*-
"""
LoRA Adapter: 注入 Decoder attention 层, 实现在线参数高效更新.

核心思想:
  y = W_frozen(x) + (alpha / r) * B @ A @ x
  A in R^(r x d_in), B in R^(d_out x r)
  初始化 B = 0, 使得初始时 BA = 0, Adapter 不干预主干.
"""
import math
import torch
import torch.nn as nn
from typing import List, Optional


class LoRALinear(nn.Module):
    """包装一个 nn.Linear, 添加 LoRA 旁路."""

    def __init__(self, original: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        d_in = original.in_features
        d_out = original.out_features

        # LoRA 低秩矩阵
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))

        # Kaiming 初始化 A, B 初始为 0 → BA = 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # 冻结原始权重
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 主干输出 + LoRA 旁路
        return self.original(x) + self.scaling * (x @ self.lora_A.T @ self.lora_B.T)

    def extra_repr(self) -> str:
        return (
            f"in={self.original.in_features}, out={self.original.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}"
        )


def inject_lora(
    decoder: nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    targets: Optional[List[str]] = None,
) -> int:
    """
    遍历 Decoder 的 TransEncoder, 将指定的 Linear 层替换为 LoRALinear.

    Args:
        decoder: Decoder2D 模块
        rank: LoRA 秩
        alpha: LoRA scaling
        targets: 要注入的 Linear 属性名列表, e.g. ["query", "key", "value"]

    Returns:
        注入的 LoRA 层数
    """
    if targets is None:
        targets = ["query", "key", "value"]

    count = 0
    # 遍历 decoder.bert_model.encoder.layer 中的每个 TransLayer
    encoder = decoder.bert_model.encoder
    for layer_idx, trans_layer in enumerate(encoder.layer):
        attn = trans_layer.attention.self  # TransSelfAttention
        for name in targets:
            if hasattr(attn, name):
                orig_linear = getattr(attn, name)
                if isinstance(orig_linear, LoRALinear):
                    continue  # 已注入
                if isinstance(orig_linear, nn.Linear):
                    lora_layer = LoRALinear(orig_linear, rank=rank, alpha=alpha)
                    setattr(attn, name, lora_layer)
                    count += 1

    # 同时注入 output 层的 dense (TransSelfOutput.dense)
    for layer_idx, trans_layer in enumerate(encoder.layer):
        out_dense = trans_layer.attention.output.dense
        if isinstance(out_dense, nn.Linear) and not isinstance(out_dense, LoRALinear):
            lora_out = LoRALinear(out_dense, rank=rank, alpha=alpha)
            trans_layer.attention.output.dense = lora_out
            count += 1

    return count


def freeze_base(model: nn.Module) -> None:
    """冻结主干网络所有参数, 只保留 LoRA 参数可训练."""
    for name, param in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            param.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    """解冻所有参数 (用于联合训练阶段)."""
    for param in model.parameters():
        param.requires_grad = True


def get_lora_params(model: nn.Module) -> List[nn.Parameter]:
    """返回所有 LoRA 参数列表."""
    params = []
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            params.append(param)
    return params


def count_lora_params(model: nn.Module) -> int:
    """统计 LoRA 参数总量."""
    return sum(p.numel() for p in get_lora_params(model))


def save_lora_state(model: nn.Module) -> dict:
    """提取所有 LoRA 参数为 state_dict."""
    return {k: v.clone() for k, v in model.named_parameters()
            if "lora_A" in k or "lora_B" in k}


def load_lora_state(model: nn.Module, state: dict) -> None:
    """恢复 LoRA 参数."""
    model_state = model.state_dict()
    for k, v in state.items():
        if k in model_state:
            model_state[k].copy_(v)
