# -*- coding: utf-8 -*-
"""
工具函数: SSIM/PSNR 计算, 数据加载, 梯度对齐计算, checkpoint 管理.
"""
import os
import sys
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


# ═══════════ 图像质量指标 ═══════════

def _gaussian_window(window_size, sigma, channels, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def _ssim(img1, img2, window_size=11, sigma=1.5, data_range=1.0):
    _, channels, h, w = img1.shape
    win = min(window_size, h, w)
    if win % 2 == 0:
        win -= 1
    win = max(win, 3)
    window = _gaussian_window(win, sigma, channels, img1.device, img1.dtype)
    padding = win // 2
    mu1 = F.conv2d(img1, window, padding=padding, groups=channels)
    mu2 = F.conv2d(img2, window, padding=padding, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channels) - mu1_mu2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_val = ssim_map.mean(dim=(1, 2, 3))
    cs_val = cs_map.mean(dim=(1, 2, 3))
    return ssim_val, cs_val


def ms_ssim(img1, img2, data_range=1.0, window_size=11, sigma=1.5, weights=None):
    if weights is None:
        weights = torch.tensor(
            [0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
            device=img1.device,
            dtype=img1.dtype,
        )
    levels = weights.numel()
    mcs = []
    for i in range(levels):
        ssim_val, cs_val = _ssim(img1, img2, window_size=window_size, sigma=sigma, data_range=data_range)
        if i < levels - 1:
            mcs.append(cs_val)
            img1 = F.avg_pool2d(img1, kernel_size=2, stride=2)
            img2 = F.avg_pool2d(img2, kernel_size=2, stride=2)
    mcs = torch.stack(mcs, dim=0)
    mcs_power = (mcs ** weights[:-1].view(-1, 1)).prod(dim=0)
    ssim_power = ssim_val ** weights[-1]
    return (mcs_power * ssim_power).mean()


def compute_psnr(img1, img2):
    """计算 batch 平均 PSNR."""
    mse = F.mse_loss(img1, img2, reduction="none")
    mse_per_sample = mse.view(img1.shape[0], -1).mean(dim=1)
    mse_per_sample = torch.clamp(mse_per_sample, min=1e-12)
    psnr_per_sample = 10 * torch.log10(1.0 / mse_per_sample)
    return psnr_per_sample.mean().item()


# ═══════════ 数据加载 ═══════════

class ImageFolderFlat(Dataset):
    """加载文件夹下所有图像 (无类别子目录)."""

    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.paths = sorted([p for p in self.root.rglob('*') if p.suffix.lower() in self.IMG_EXTS])
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0


def build_transform(image_size=128):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.25), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])


def build_dataloaders(
    train_root='./data/trainA',
    val_root='./data/valA',
    batch_size=32,
    image_size=128,
):
    transform = build_transform(image_size)
    trainset = ImageFolderFlat(root=train_root, transform=transform)
    valset = ImageFolderFlat(root=val_root, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=4)
    return trainloader, valloader


# ═══════════ 梯度对齐 ═══════════

def compute_gradient_cosine(model, loss_a, loss_b, params=None):
    """
    计算两个 loss 关于模型参数的梯度余弦相似度.

    Args:
        model: 模型
        loss_a: 第一个 loss (如 L_ssl)
        loss_b: 第二个 loss (如 L_task)
        params: 要计算梯度的参数列表 (默认全部)

    Returns:
        cos: 余弦相似度标量
    """
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]

    # 计算 loss_a 的梯度
    grads_a = torch.autograd.grad(loss_a, params, retain_graph=True, create_graph=False, allow_unused=True)
    # 计算 loss_b 的梯度
    grads_b = torch.autograd.grad(loss_b, params, retain_graph=True, create_graph=False, allow_unused=True)

    # 展平并计算余弦 (跳过 None 梯度)
    vecs_a, vecs_b = [], []
    for ga, gb in zip(grads_a, grads_b):
        if ga is not None and gb is not None:
            vecs_a.append(ga.flatten())
            vecs_b.append(gb.flatten())
    if not vecs_a:
        return 0.0
    vec_a = torch.cat(vecs_a)
    vec_b = torch.cat(vecs_b)

    cos = F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item()
    return cos


# ═══════════ Checkpoint 管理 ═══════════

def save_checkpoint(
    path,
    model,
    ttt_head=None,
    drift_detector=None,
    optimizer=None,
    epoch=0,
    best_psnr=0.0,
    extra=None,
):
    """保存完整 checkpoint."""
    ckpt = {
        "epoch": epoch,
        "best_psnr": best_psnr,
        "model_state": model.state_dict(),
    }
    if ttt_head is not None:
        ckpt["ttt_head_state"] = ttt_head.state_dict()
    if drift_detector is not None:
        ckpt["drift_detector_state"] = drift_detector.state_dict()
    if optimizer is not None:
        ckpt["optimizer_state"] = optimizer.state_dict()
    if extra:
        ckpt.update(extra)

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(ckpt, path)
    print(f"[Checkpoint] Saved to {path}")


def load_checkpoint(path, model, ttt_head=None, drift_detector=None, optimizer=None):
    """加载 checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)

    if ttt_head is not None and "ttt_head_state" in ckpt:
        ttt_head.load_state_dict(ckpt["ttt_head_state"])
    if drift_detector is not None and "drift_detector_state" in ckpt:
        drift_detector.load_state_dict(ckpt["drift_detector_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    epoch = ckpt.get("epoch", 0)
    best_psnr = ckpt.get("best_psnr", 0.0)
    print(f"[Checkpoint] Loaded from {path}, epoch={epoch}, best_psnr={best_psnr:.2f}")
    return ckpt
