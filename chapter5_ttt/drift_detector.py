# -*- coding: utf-8 -*-
"""
双层漂移检测器: 判断信道是否发生漂移, 决定是否触发 TTT 更新.

第一层: 能量统计检测 (快速, 零计算量)
  - 比较 z' 的一阶矩 mu 和二阶矩 sigma 与训练期统计量的偏差
  - 偏差超过 tau1 → 进入第二层

第二层: L_ssl 门控 (精确, 需 TTT Head 前向一次)
  - 计算 mask prediction loss
  - L_ssl > tau2 → 确认漂移, 触发 TTT 更新
"""
import torch
import torch.nn as nn
from typing import Optional
import copy


class DriftDetector:
    """
    双层漂移检测器.

    使用流程:
    1. 训练结束后调用 calibrate() 设定阈值
    2. 推理时对每帧调用 should_adapt() 判断是否更新
    """

    def __init__(
        self,
        tau1: Optional[float] = None,
        tau2: Optional[float] = None,
        calibration_sigma: float = 2.0,
    ):
        self.tau1 = tau1          # 第一层阈值
        self.tau2 = tau2          # 第二层阈值
        self.calibration_sigma = calibration_sigma

        # 训练期统计量 (calibrate 后填充)
        self.train_mu_energy: Optional[float] = None
        self.train_sigma_energy: Optional[float] = None
        self.train_mu_ssl: Optional[float] = None
        self.train_sigma_ssl: Optional[float] = None

        # 运行统计 (EMA)
        self._ema_mu: Optional[float] = None
        self._ema_sigma: Optional[float] = None
        self._ema_decay = 0.99

    def calibrate(
        self,
        loader,
        ttt_head: nn.Module,
        device: torch.device,
        mask_ratio: float = 0.5,
    ) -> None:
        """
        校准漂移检测器.

        Args:
            loader: 产出 (z_prime, hidden) 对的 dataloader
            ttt_head: TTT Head 模块
            device: 设备
            mask_ratio: mask 比例
        """
        energies = []
        ssl_losses = []

        ttt_head.eval()
        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                    z_prime = batch[0].to(device)
                    hidden = batch[1].to(device)
                else:
                    # 单张量 fallback
                    z_prime = batch[0].to(device) if isinstance(batch, (tuple, list)) else batch.to(device)
                    hidden = z_prime  # fallback: 用 z' 代替

                energy = z_prime.pow(2).mean(dim=(-1, -2))
                energies.extend(energy.cpu().tolist())

                loss, _ = ttt_head(hidden, mask_ratio)
                ssl_losses.append(loss.item())

        energies = torch.tensor(energies)
        self.train_mu_energy = energies.mean().item()
        self.train_sigma_energy = energies.std().item()
        self.tau1 = self.train_mu_energy + self.calibration_sigma * self.train_sigma_energy

        ssl_losses = torch.tensor(ssl_losses)
        self.train_mu_ssl = ssl_losses.mean().item()
        self.train_sigma_ssl = ssl_losses.std().item()
        self.tau2 = self.train_mu_ssl + self.calibration_sigma * self.train_sigma_ssl

        # 初始化 EMA
        self._ema_mu = self.train_mu_energy
        self._ema_sigma = self.train_sigma_energy

        print(f"[DriftDetector] Calibrated: tau1={self.tau1:.4f}, tau2={self.tau2:.4f}")
        print(f"  Energy: mu={self.train_mu_energy:.4f}, sigma={self.train_sigma_energy:.4f}")
        print(f"  SSL:    mu={self.train_mu_ssl:.4f}, sigma={self.train_sigma_ssl:.4f}")

    def check_energy(self, z_prime: torch.Tensor) -> bool:
        """
        第一层: 能量统计检测.
        返回 True 表示能量偏差超过阈值, 需要进入第二层.
        """
        if self.tau1 is None:
            return True  # 未校准, 保守地进入第二层

        # 与 calibrate 一致: 按样本计算能量, 取 batch 均值
        energy_per_sample = z_prime.pow(2).mean(dim=(-1, -2))  # (B,)
        energy = energy_per_sample.mean().item()

        # 更新 EMA
        if self._ema_mu is not None:
            self._ema_mu = self._ema_decay * self._ema_mu + (1 - self._ema_decay) * energy
        else:
            self._ema_mu = energy

        return energy > self.tau1

    def check_ssl(self, ttt_head: nn.Module, hidden: torch.Tensor, mask_ratio: float = 0.5) -> bool:
        """
        第二层: L_ssl 门控.
        返回 True 表示 SSL loss 超过阈值, 确认漂移.

        Args:
            hidden: (B, N, hidden_size) Decoder 中间表征 (TTT Head 作用于此)
        """
        if self.tau2 is None:
            return True

        with torch.no_grad():
            loss, _ = ttt_head(hidden, mask_ratio)
            return loss.item() > self.tau2

    def should_adapt(
        self,
        z_prime: torch.Tensor,
        ttt_head: nn.Module,
        mask_ratio: float = 0.5,
        hidden: torch.Tensor = None,
    ) -> bool:
        """
        组合双层判断:
        1. 先检查 z' 能量 (快)
        2. 能量异常 → 检查 hidden 上的 SSL loss (慢但精确)
        3. 两者都异常 → 确认漂移, 触发 TTT

        Args:
            z_prime: (B, N, channel_dim) 信道输出 (用于能量检测)
            hidden: (B, N, hidden_size) Decoder 中间表征 (用于 SSL 检测)
                    若为 None, 则跳过第二层 (只靠能量判断)
        """
        if not self.check_energy(z_prime):
            return False
        if hidden is None:
            return True  # 能量异常但没有 hidden, 保守地触发
        return self.check_ssl(ttt_head, hidden, mask_ratio)

    def state_dict(self) -> dict:
        return {
            "tau1": self.tau1,
            "tau2": self.tau2,
            "train_mu_energy": self.train_mu_energy,
            "train_sigma_energy": self.train_sigma_energy,
            "train_mu_ssl": self.train_mu_ssl,
            "train_sigma_ssl": self.train_sigma_ssl,
            "calibration_sigma": self.calibration_sigma,
            "ema_mu": self._ema_mu,
            "ema_sigma": self._ema_sigma,
        }

    def load_state_dict(self, state: dict) -> None:
        self.tau1 = state["tau1"]
        self.tau2 = state["tau2"]
        self.train_mu_energy = state["train_mu_energy"]
        self.train_sigma_energy = state["train_sigma_energy"]
        self.train_mu_ssl = state["train_mu_ssl"]
        self.train_sigma_ssl = state["train_sigma_ssl"]
        self.calibration_sigma = state["calibration_sigma"]
        self._ema_mu = state.get("ema_mu")
        self._ema_sigma = state.get("ema_sigma")
