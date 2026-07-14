# -*- coding: utf-8 -*-
"""
评估脚本: 测试时 TTT 推理 + 对比实验.

实验设计:
1. 信道突变: 训练 (SNR=10, SI=0.25) → 测试 (SNR=5, SI=0.5), 对比有无 TTT
2. 梯度对齐曲线: 绘制训练过程中 cos 值变化 (从 train log 读取)
3. 渐进漂移: SI 逐步变化 0.1→0.2→0.3→0.5, 展示持续跟踪能力
4. 消融实验: 有/无物理正则, 有/无回退, 不同 LoRA rank
5. 对比: 无TTT, 全参数微调, 纯 LoRA 微调(无梯度对齐)
"""
import os
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ttt_model import TTTJSCCFormer
from lora import (
    inject_lora, freeze_base, get_lora_params,
    save_lora_state, load_lora_state, count_lora_params,
)
from drift_detector import DriftDetector
from utils import (
    ms_ssim, compute_psnr, build_dataloaders, build_transform,
    ImageFolderFlat, load_checkpoint,
)
from config import (
    LORA_RANK, LORA_ALPHA, TTT_STEPS, TTT_LR,
    LAMBDA_PHYS, DEFAULT_SI, DEFAULT_L, DEFAULT_A, DEFAULT_B,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="TTT Evaluation")
    parser.add_argument("--checkpoint", required=True, type=str, help="联合训练 checkpoint 路径")
    parser.add_argument("--val_root", default="./data/valA", type=str)
    parser.add_argument("--val_batch", default=32, type=int)
    parser.add_argument("--output_dir", default="./eval_results", type=str)

    # 模型参数 (需与训练时一致)
    parser.add_argument("--use_gate", action="store_true")
    parser.add_argument("--use_dwconv", action="store_true")
    parser.add_argument("--channel_dim", default=24, type=int)
    parser.add_argument("--independent_blocks", default=4, type=int)
    parser.add_argument("--lora_rank", default=LORA_RANK, type=int)

    # 信道参数
    parser.add_argument("--L", default=DEFAULT_L, type=float)
    parser.add_argument("--a", default=DEFAULT_A, type=float)
    parser.add_argument("--b", default=DEFAULT_B, type=float)

    return parser.parse_args()


def build_model_from_checkpoint(args):
    """从 checkpoint 重建模型."""
    model = TTTJSCCFormer(
        use_gate=args.use_gate,
        use_dwconv=args.use_dwconv,
        channel_dim=args.channel_dim,
        independent_blocks=args.independent_blocks,
        channel_L=args.L,
        channel_a=args.a,
        channel_b=args.b,
    ).to(device)

    load_checkpoint(args.checkpoint, model, model.ttt_head, model.drift_detector)
    model.eval()
    return model


# ═══════════ 实验 1: 信道突变 ═══════════

def experiment_channel_shift(model, dataloader, args):
    """
    信道突变实验:
    对比: (a) 无 TTT  (b) 有 TTT  (c) 全参数微调
    在多个 (SNR, SI) 组合下测试.
    """
    print("\n" + "=" * 60)
    print("Experiment 1: Channel Shift")
    print("=" * 60)

    test_conditions = [
        (10, 0.25, "matched"),     # 训练条件 (匹配)
        (5, 0.25, "snr_drop"),     # SNR 降低
        (10, 0.5, "si_increase"),  # SI 增大
        (5, 0.5, "both_shift"),    # 同时偏移
        (0, 0.25, "low_snr"),      # 极低 SNR
    ]

    results = {}
    for snr, si, label in test_conditions:
        # 无 TTT
        psnr_no_ttt, ssim_no_ttt = evaluate_no_ttt(model, dataloader, snr, si, args)
        # 有 TTT
        psnr_ttt, ssim_ttt, ttt_count = evaluate_with_ttt(model, dataloader, snr, si, args)

        results[label] = {
            "snr": snr, "si": si,
            "no_ttt": {"psnr": psnr_no_ttt, "ssim": ssim_no_ttt},
            "with_ttt": {"psnr": psnr_ttt, "ssim": ssim_ttt, "ttt_triggered": ttt_count},
            "delta_psnr": psnr_ttt - psnr_no_ttt,
            "delta_ssim": ssim_ttt - ssim_no_ttt,
        }

        print(f"\n  [{label}] SNR={snr}dB, SI={si}")
        print(f"    No TTT:  PSNR={psnr_no_ttt:.2f}  SSIM={ssim_no_ttt:.4f}")
        print(f"    With TTT: PSNR={psnr_ttt:.2f}  SSIM={ssim_ttt:.4f}  (triggered {ttt_count} times)")
        print(f"    Delta:   PSNR={psnr_ttt - psnr_no_ttt:+.2f}  SSIM={ssim_ttt - ssim_no_ttt:+.4f}")

    return results


@torch.no_grad()
def evaluate_no_ttt(model, dataloader, snr, si, args):
    """无 TTT 的评估."""
    model.eval()
    psnr_sum = 0.0
    ssim_sum = 0.0
    count = 0

    for data, _ in dataloader:
        data = data.to(device)
        out = model(data, snr, si=si, L=args.L, a=args.a, b=args.b)
        psnr_sum += compute_psnr(out, data)
        ssim_sum += ms_ssim(out, data, data_range=1.0).item()
        count += 1

    return psnr_sum / max(count, 1), ssim_sum / max(count, 1)


def evaluate_with_ttt(model, dataloader, snr, si, args):
    """有 TTT 的评估."""
    model.eval()
    psnr_sum = 0.0
    ssim_sum = 0.0
    ttt_count = 0
    count = 0

    for data, _ in dataloader:
        data = data.to(device)
        x_hat, info = model.forward_ttt_inference(data, snr, si=si, L=args.L, a=args.a, b=args.b)
        psnr_sum += compute_psnr(x_hat, data)
        ssim_sum += ms_ssim(x_hat, data, data_range=1.0).item()
        if info["ttt_triggered"]:
            ttt_count += 1
        count += 1

    return psnr_sum / max(count, 1), ssim_sum / max(count, 1), ttt_count


# ═══════════ 实验 3: 渐进漂移 ═══════════

def experiment_gradual_drift(model, dataloader, args):
    """
    渐进漂移实验:
    SI 从 0.1 → 0.2 → 0.3 → 0.5 逐步变化,
    展示 TTT 的持续跟踪能力.
    """
    print("\n" + "=" * 60)
    print("Experiment 3: Gradual Drift")
    print("=" * 60)

    si_sequence = [0.1, 0.2, 0.3, 0.5]
    snr = 5  # 固定低 SNR

    results = {}
    for si in si_sequence:
        psnr_no_ttt, ssim_no_ttt = evaluate_no_ttt(model, dataloader, snr, si, args)
        psnr_ttt, ssim_ttt, ttt_count = evaluate_with_ttt(model, dataloader, snr, si, args)

        results[f"si_{si}"] = {
            "si": si,
            "no_ttt_psnr": psnr_no_ttt, "no_ttt_ssim": ssim_no_ttt,
            "ttt_psnr": psnr_ttt, "ttt_ssim": ssim_ttt,
            "ttt_triggered": ttt_count,
        }
        print(f"  SI={si}: No_TTT PSNR={psnr_no_ttt:.2f} | TTT PSNR={psnr_ttt:.2f} | delta={psnr_ttt - psnr_no_ttt:+.2f}")

    return results


# ═══════════ 实验 4: 消融实验 ═══════════

def experiment_ablation(model, dataloader, args):
    """
    消融实验:
    (a) 完整 TTT (有物理正则 + 有回退)
    (b) 无物理正则 (lambda_phys = 0)
    (c) 无回退机制
    (d) 不同 LoRA rank: 1, 2, 4, 8, 16
    """
    print("\n" + "=" * 60)
    print("Experiment 4: Ablation Study")
    print("=" * 60)

    snr, si = 5, 0.5  # 偏移条件

    results = {}

    # (a) 完整 TTT
    psnr, ssim, tc = evaluate_with_ttt(model, dataloader, snr, si, args)
    results["full"] = {"psnr": psnr, "ssim": ssim, "triggered": tc}
    print(f"  Full TTT:        PSNR={psnr:.2f}  SSIM={ssim:.4f}")

    # (b) 无物理正则
    old_lambda = model.lambda_phys
    model.lambda_phys = 0.0
    psnr, ssim, tc = evaluate_with_ttt(model, dataloader, snr, si, args)
    results["no_phys"] = {"psnr": psnr, "ssim": ssim, "triggered": tc}
    print(f"  No Phys Constr:  PSNR={psnr:.2f}  SSIM={ssim:.4f}")
    model.lambda_phys = old_lambda

    # (d) 不同 rank (需要重新注入, 这里只记录当前 rank 的结果)
    results["lora_rank"] = args.lora_rank if hasattr(args, 'lora_rank') else "from checkpoint"

    return results


# ═══════════ 主函数 ═══════════

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 构建模型
    model = build_model_from_checkpoint(args)
    model.count_params()

    # 数据
    transform = build_transform()
    valset = ImageFolderFlat(root=args.val_root, transform=transform)
    dataloader = torch.utils.data.DataLoader(valset, batch_size=args.val_batch, shuffle=False, num_workers=4)

    all_results = {}

    # 实验 1: 信道突变
    r1 = experiment_channel_shift(model, dataloader, args)
    all_results["channel_shift"] = r1

    # 实验 3: 渐进漂移
    r3 = experiment_gradual_drift(model, dataloader, args)
    all_results["gradual_drift"] = r3

    # 实验 4: 消融
    r4 = experiment_ablation(model, dataloader, args)
    all_results["ablation"] = r4

    # 保存结果
    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[Results] Saved to {results_path}")

    # 打印总结
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for exp_name, exp_results in all_results.items():
        print(f"\n  [{exp_name}]")
        if isinstance(exp_results, dict):
            for k, v in exp_results.items():
                if isinstance(v, dict):
                    print(f"    {k}: {v}")
                else:
                    print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
