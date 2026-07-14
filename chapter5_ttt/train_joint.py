# -*- coding: utf-8 -*-
"""
联合训练脚本: L_task + L_ssl + 梯度对齐记录.

核心改动 (相比 train.py):
1. 使用 TTTJSCCFormer 替代 JSCCFormerOpenLoop
2. loss = L_task(MSE + MS-SSIM) + lambda_ssl * L_ssl
3. 每 N 步计算 cos(grad_L_ssl, grad_L_task) 并记录
4. 训练结束后自动 calibrate DriftDetector
5. 保存 checkpoint 包含: 主干 + TTT Head + LoRA + 统计量
"""
import os
import sys
import csv
import time
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# 确保能导入本目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ttt_model import TTTJSCCFormer
from lora import get_lora_params, count_lora_params
from utils import (
    ms_ssim, compute_psnr, compute_gradient_cosine,
    build_dataloaders, save_checkpoint, load_checkpoint,
)
from config import (
    LORA_RANK, LORA_ALPHA, LORA_TARGETS,
    TTT_HIDDEN_DIM, TTT_MASK_RATIO,
    LAMBDA_SSL, LAMBDA_PHYS, LAMBDA_MS_SSIM,
    DEFAULT_SNR_MIN, DEFAULT_SNR_MAX, DEFAULT_SI,
    DEFAULT_L, DEFAULT_A, DEFAULT_B,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="TTT Joint Training")
    # 训练参数
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument("--lr", default=5e-5, type=float)
    parser.add_argument("--train_batch", default=64, type=int)
    parser.add_argument("--val_batch", default=64, type=int)
    parser.add_argument("--ms_ssim_lambda", default=LAMBDA_MS_SSIM, type=float)
    parser.add_argument("--lambda_ssl", default=LAMBDA_SSL, type=float)

    # 信道参数
    parser.add_argument("--snr_min", default=DEFAULT_SNR_MIN, type=float)
    parser.add_argument("--snr_max", default=DEFAULT_SNR_MAX, type=float)
    parser.add_argument("--si", default=DEFAULT_SI, type=float)
    parser.add_argument("--L", default=DEFAULT_L, type=float)
    parser.add_argument("--a", default=DEFAULT_A, type=float)
    parser.add_argument("--b", default=DEFAULT_B, type=float)

    # 模型参数
    parser.add_argument("--use_gate", action="store_true")
    parser.add_argument("--use_dwconv", action="store_true")
    parser.add_argument("--dwconv_kernel", default=3, type=int)
    parser.add_argument("--independent_blocks", default=4, type=int)
    parser.add_argument("--channel_dim", default=24, type=int)

    # TTT 参数
    parser.add_argument("--lora_rank", default=LORA_RANK, type=int)
    parser.add_argument("--lora_alpha", default=LORA_ALPHA, type=float)

    # 数据路径
    parser.add_argument("--train_root", default="./data/trainA", type=str)
    parser.add_argument("--val_root", default="./data/valA", type=str)

    # 输出
    parser.add_argument("--ckpt_dir", default="./checkpoints_ttt", type=str)
    parser.add_argument("--log_dir", default="./logs_ttt", type=str)

    # 恢复训练
    parser.add_argument("--resume", default=None, type=str, help="checkpoint path to resume")
    parser.add_argument("--pretrained", default=None, type=str, help="pretrained backbone checkpoint")

    # 梯度对齐记录
    parser.add_argument("--grad_cos_interval", default=50, type=int, help="每 N 步记录一次梯度余弦")

    return parser.parse_args()


def sample_channel_params(args):
    snr = np.random.uniform(args.snr_min, args.snr_max)
    return snr, args.si


def train_one_epoch(
    model, trainloader, optimizer, loss_func, args, epoch, grad_cos_log=None,
):
    model.train()
    step = 0
    report_loss = 0.0
    report_loss_task = 0.0
    report_loss_ssl = 0.0
    report_ms_ssim = 0.0
    report_grad_cos = []
    report_ms_steps = 0

    for in_data, _ in trainloader:
        in_data = in_data.to(device)
        step += 1

        snr, si = sample_channel_params(args)
        optimizer.zero_grad()

        # 联合前向
        x_hat, z_prime, L_ssl = model.forward_train(
            in_data, snr, si=si, L=args.L, a=args.a, b=args.b,
        )

        # L_task
        L_mse = loss_func(x_hat, in_data)
        L_task = L_mse
        if args.ms_ssim_lambda > 0:
            ms_ssim_val = ms_ssim(x_hat, in_data, data_range=1.0)
            L_task = L_mse + args.ms_ssim_lambda * (1.0 - ms_ssim_val)
            report_ms_ssim += ms_ssim_val.item()
            report_ms_steps += 1

        # 总 loss
        loss = L_task + args.lambda_ssl * L_ssl

        # 梯度对齐 (在 backward 之前计算)
        if grad_cos_log is not None and step % args.grad_cos_interval == 0:
            # 只对共享参数 (LoRA + TTT Head) 计算梯度余弦
            shared_params = get_lora_params(model) + list(model.ttt_head.parameters())
            try:
                cos = compute_gradient_cosine(model, L_ssl, L_task, params=shared_params)
                report_grad_cos.append(cos)
            except Exception:
                pass  # 梯度计算可能失败, 跳过

        loss.backward()
        optimizer.step()

        report_loss += loss.item()
        report_loss_task += L_task.item()
        report_loss_ssl += L_ssl.item()

    avg_loss = report_loss / max(step, 1)
    avg_task = report_loss_task / max(step, 1)
    avg_ssl = report_loss_ssl / max(step, 1)
    avg_ms = report_ms_ssim / report_ms_steps if report_ms_steps > 0 else None
    avg_cos = np.mean(report_grad_cos) if report_grad_cos else None

    return {
        "loss": avg_loss,
        "loss_task": avg_task,
        "loss_ssl": avg_ssl,
        "ms_ssim": avg_ms,
        "grad_cos": avg_cos,
    }


@torch.no_grad()
def validate(model, valloader, loss_func, args):
    model.eval()
    val_loss = 0.0
    val_psnr_sum = 0.0
    val_steps = 0

    for val_data, _ in valloader:
        val_data = val_data.to(device)
        snr, si = sample_channel_params(args)
        val_out = model(val_data, snr, si=si, L=args.L, a=args.a, b=args.b)
        vl = loss_func(val_out, val_data)
        val_loss += vl.item()
        val_psnr_sum += compute_psnr(val_out, val_data)
        val_steps += 1

    avg_loss = val_loss / max(val_steps, 1)
    avg_psnr = val_psnr_sum / max(val_steps, 1)
    return avg_loss, avg_psnr


def main():
    args = parse_args()
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # ─── 构建模型 ───
    model = TTTJSCCFormer(
        use_gate=args.use_gate,
        use_dwconv=args.use_dwconv,
        dwconv_kernel=args.dwconv_kernel,
        channel_dim=args.channel_dim,
        independent_blocks=args.independent_blocks,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lambda_ssl=args.lambda_ssl,
        channel_L=args.L,
        channel_a=args.a,
        channel_b=args.b,
    ).to(device)

    model.count_params()

    # 加载预训练主干 (可选)
    if args.pretrained:
        model.load_pretrained_backbone(args.pretrained)

    # ─── 数据 ───
    trainloader, valloader = build_dataloaders(
        train_root=args.train_root,
        val_root=args.val_root,
        batch_size=args.train_batch,
    )

    # ─── 优化器 & Loss ───
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
    )
    loss_func = nn.MSELoss()

    # ─── 恢复训练 ───
    epoch_start = 0
    best_psnr = 0.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, model.ttt_head, model.drift_detector, optimizer)
        epoch_start = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("best_psnr", 0.0)

    # ─── CSV 日志 ───
    csv_path = os.path.join(args.log_dir, "train_joint.csv")
    grad_cos_path = os.path.join(args.log_dir, "grad_cos.jsonl")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "loss_task", "loss_ssl", "ms_ssim", "val_loss", "val_psnr", "grad_cos", "time"])

    # ─── 训练循环 ───
    for epoch in range(epoch_start, args.epochs):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, trainloader, optimizer, loss_func, args, epoch,
            grad_cos_log=True,
        )

        val_loss, val_psnr = validate(model, valloader, loss_func, args)
        epoch_time = time.time() - t0

        # 日志
        ms_text = f"{train_metrics['ms_ssim']:.4f}" if train_metrics["ms_ssim"] else "n/a"
        cos_text = f"{train_metrics['grad_cos']:.4f}" if train_metrics["grad_cos"] else "n/a"
        print(
            f"Epoch [{epoch}] "
            f"loss={train_metrics['loss']:.6f} "
            f"task={train_metrics['loss_task']:.6f} "
            f"ssl={train_metrics['loss_ssl']:.6f} "
            f"ms_ssim={ms_text} "
            f"val_loss={val_loss:.6f} val_psnr={val_psnr:.2f} "
            f"cos={cos_text} "
            f"time={epoch_time:.1f}s"
        )

        # CSV
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_metrics["loss"], train_metrics["loss_task"],
                train_metrics["loss_ssl"], train_metrics["ms_ssim"],
                val_loss, val_psnr, train_metrics["grad_cos"], epoch_time,
            ])

        # 梯度对齐 JSONL
        if train_metrics["grad_cos"] is not None:
            with open(grad_cos_path, "a") as f:
                f.write(json.dumps({"epoch": epoch, "step": epoch, "cos": train_metrics["grad_cos"]}) + "\n")

        # 保存 checkpoint
        if epoch > 100 and val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(
                os.path.join(args.ckpt_dir, "joint_best.pth"),
                model, model.ttt_head, model.drift_detector, optimizer,
                epoch=epoch, best_psnr=best_psnr,
                extra={"args": vars(args)},
            )
            print(f"  -> New best PSNR: {best_psnr:.2f}")

        # 每 50 epoch 保存一次 last
        if (epoch + 1) % 50 == 0:
            save_checkpoint(
                os.path.join(args.ckpt_dir, "joint_last.pth"),
                model, model.ttt_head, model.drift_detector, optimizer,
                epoch=epoch, best_psnr=best_psnr,
                extra={"args": vars(args)},
            )

    # ─── 训练结束: 校准 DriftDetector ───
    print("\n[Calibration] Calibrating DriftDetector on training set...")
    model.calibrate_detector(
        trainloader, device,
        snr=np.mean([args.snr_min, args.snr_max]),
        si=args.si, L=args.L, a=args.a, b=args.b,
    )

    # 保存最终 checkpoint (包含校准后的统计量)
    save_checkpoint(
        os.path.join(args.ckpt_dir, "joint_final.pth"),
        model, model.ttt_head, model.drift_detector, optimizer,
        epoch=args.epochs - 1, best_psnr=best_psnr,
        extra={"args": vars(args)},
    )
    print(f"\n[DONE] Training complete. Best PSNR: {best_psnr:.2f}")


if __name__ == "__main__":
    main()
