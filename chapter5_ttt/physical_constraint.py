# -*- coding: utf-8 -*-
"""
物理约束正则 L_phys: 限制 LoRA 更新在水下信道物理可行域内.

核心原理:
  水下光信道遵循 Beer-Lambert 衰减 + Gamma-Gamma 湍流:
    P_received = P_sent * exp(-c * L) * h_turbulence
  其中 c = a + b (消光系数), L = 传播距离, h ~ GammaGamma(alpha, beta).

  物理约束确保:
  1. 修复后信号能量不应超过接收信号能量 (能量守恒)
  2. 最大允许增益受 Beer-Lambert 衰减约束
"""
import math
import torch


def physical_constraint_loss(
    z_out: torch.Tensor,
    z_prime: torch.Tensor,
    L: float = 1.0,
    a: float = 0.114,
    b: float = 0.037,
    c: float = None,
    max_gain_factor: float = 2.0,
) -> torch.Tensor:
    """
    物理约束正则.

    Args:
        z_out: (B, N, D) LoRA 修复后的特征
        z_prime: (B, N, D) 原始接收特征 (信道输出)
        L: 传播距离 (m)
        a: 吸收系数
        b: 散射系数
        c: 消光系数 (若 None 则 c = a + b)
        max_gain_factor: 最大允许增益因子 (相对于 Beer-Lambert 衰减的倒数)

    Returns:
        L_phys: 标量张量
    """
    if c is None:
        c = a + b

    # ─── 1. 能量守恒约束 ───
    # 修复后的能量不应超过接收能量的 max_gain_factor 倍
    # (理想情况下, 修复只能补偿信道损失, 不能无中生有)
    energy_out = z_out.pow(2).mean()        # 修复后平均能量
    energy_in = z_prime.pow(2).mean()       # 接收平均能量

    # 基于 Beer-Lambert 计算理论最大能量恢复
    # P_received / P_sent = exp(-c * L)
    # 所以最大恢复增益 = 1 / exp(-c * L) = exp(c * L)
    # 但实际不应完全恢复 (因为有噪声), 用 max_gain_factor 控制
    path_loss = math.exp(-c * L)
    max_allowed_gain = min(math.exp(c * L), max_gain_factor)
    max_allowed_energy = energy_in * max_allowed_gain

    # 能量超过上界时惩罚
    energy_violation = torch.relu(energy_out - max_allowed_energy)
    L_energy = energy_violation.pow(2)

    # ─── 2. 功率谱一致性约束 ───
    # 修复后 token 间的功率分布应与接收信号保持结构一致性
    # (不应让某些 token 能量暴涨而其他 token 能量暴跌)
    pwr_out = z_out.pow(2).mean(dim=-1)     # (B, N)
    pwr_in = z_prime.pow(2).mean(dim=-1)    # (B, N)

    # 功率变化的标准差: 衡量修复是否"均匀"
    pwr_ratio = pwr_out / (pwr_in + 1e-8)   # (B, N)
    ratio_std = pwr_ratio.std(dim=-1).mean()  # 标量

    # 功率比应该接近 max_gain_factor 以内
    L_consistency = torch.relu(ratio_std - max_gain_factor)

    L_phys = L_energy + 0.5 * L_consistency

    return L_phys
