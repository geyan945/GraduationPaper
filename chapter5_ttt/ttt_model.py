# -*- coding: utf-8 -*-
"""
TTTJSCCFormer: 组合 JSCCFormer + TTT Head + LoRA + DriftDetector 的完整包装器.

数据流:
  x → Encoder → z → Channel → z' → Decoder(LoRA) → [Transformer输出 h] → TTT Head → L_ssl
                                    ↑                                         ↓
                              DriftDetector(用z'能量)                  gradient → LoRA params
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

# 导入现有模型
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "MyPaper" / "proj" / "My"))
from jsccformer import (
    TransConfig,
    Encoder2D,
    Decoder2D,
    CorrelatedGammaGammaChannel,
)

from lora import inject_lora, freeze_base, get_lora_params, save_lora_state, load_lora_state
from ttt_head import TTTHead
from drift_detector import DriftDetector
from physical_constraint import physical_constraint_loss
from config import (
    LORA_RANK, LORA_ALPHA, LORA_TARGETS,
    TTT_HIDDEN_DIM, TTT_MASK_RATIO, TTT_STEPS, TTT_LR,
    LAMBDA_SSL, LAMBDA_PHYS,
    DRIFT_CALIBRATION_SIGMA,
    DEFAULT_HIDDEN_SIZE,
)


class TTTJSCCFormer(nn.Module):
    """
    完整 TTT 语义通信系统.

    组件:
    - Encoder2D + CorrelatedGammaGammaChannel + Decoder2D (主干)
    - TTTHead (自监督预测头, 作用在 Decoder Transformer 输出上)
    - LoRA Adapter (注入 Decoder attention 层)
    - DriftDetector (基于 z' 能量统计的漂移检测)

    关键设计:
    - TTT Head 作用在 Decoder 中间表征 (hidden_size=512) 而非 z' (channel_dim=24),
      使得 L_ssl 的梯度能反向传播到 LoRA 参数.
    - DriftDetector 使用 z' 的能量统计 (信道输出, 直接反映信道退化).
    """

    def __init__(
        self,
        # 主干参数
        patch_size=(8, 8),
        in_channels=3,
        out_channels=3,
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        intermediate_size=2048,
        channel_dim=24,
        use_gate=False,
        use_dwconv=False,
        dwconv_kernel=3,
        channel_type="gamma-gamma",
        gg_alpha=4.0,
        gg_beta=2.0,
        use_sigmoid=True,
        independent_blocks=4,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        # TTT 参数
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_targets=None,
        ttt_hidden_dim=TTT_HIDDEN_DIM,
        ttt_mask_ratio=TTT_MASK_RATIO,
        ttt_steps=TTT_STEPS,
        ttt_lr=TTT_LR,
        lambda_ssl=LAMBDA_SSL,
        lambda_phys=LAMBDA_PHYS,
        # 物理约束参数
        channel_L=1.0,
        channel_a=0.114,
        channel_b=0.037,
    ):
        super().__init__()

        if lora_targets is None:
            lora_targets = LORA_TARGETS

        self.patch_size = patch_size
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.channel_dim = channel_dim
        self.hidden_size = hidden_size
        self.ttt_mask_ratio = ttt_mask_ratio
        self.ttt_steps = ttt_steps
        self.ttt_lr = ttt_lr
        self.lambda_ssl = lambda_ssl
        self.lambda_phys = lambda_phys
        self.channel_L = channel_L
        self.channel_a = channel_a
        self.channel_b = channel_b

        # ─── 构建主干 ───
        config = TransConfig(
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            max_position_embeddings=512,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            hidden_dropout_prob=hidden_dropout_prob,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            use_gate=use_gate,
            use_dwconv=use_dwconv,
            dwconv_kernel=dwconv_kernel,
        )
        self.encoder_2d = Encoder2D(config, channel_dim)
        self.decoder_tran = Decoder2D(config, channel_dim, use_sigmoid=use_sigmoid)
        self.channel = CorrelatedGammaGammaChannel(
            gg_alpha=gg_alpha, gg_beta=gg_beta,
            independent_blocks=independent_blocks,
        )

        # ─── 注入 LoRA 到 Decoder ───
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        num_lora = inject_lora(self.decoder_tran, rank=lora_rank, alpha=lora_alpha, targets=lora_targets)
        print(f"[TTTJSCCFormer] Injected {num_lora} LoRA layers (rank={lora_rank}, alpha={lora_alpha})")

        # ─── TTT Head (作用在 Decoder Transformer 输出上, 维度 = hidden_size) ───
        self.ttt_head = TTTHead(hidden_size=hidden_size, predict_dim=ttt_hidden_dim)

        # ─── Drift Detector (基于 z' 能量统计) ───
        self.drift_detector = DriftDetector(calibration_sigma=DRIFT_CALIBRATION_SIGMA)

    # ═══════════ 分步前向 ═══════════

    def _encode(self, x):
        """x → Encoder → z"""
        return self.encoder_2d(x)

    def _channel_forward(self, z, input_snr, **channel_kwargs):
        """z → Channel → z'"""
        if isinstance(input_snr, str):
            raise ValueError("input_snr must be numeric")
        batch_size = z.shape[0]
        snr = np.broadcast_to(input_snr, (batch_size, 1)).copy()
        return self.channel(z, snr, return_fading=False, **channel_kwargs)

    def _decode_with_features(self, z_prime, h_patch, w_patch):
        """
        z' → Decoder → (patches, hidden_features)
        hidden_features = Decoder Transformer 编码器输出 (B, N, hidden_size)
        """
        decoder = self.decoder_tran
        # 手动展开 Decoder2D.forward()
        bert = decoder.bert_model  # ReceiverModel2d
        dense_out = bert.dense(z_prime)  # SiameseLinear
        embedding_output = bert.embeddings(input_ids=dense_out)
        encoder_layers = bert.encoder(embedding_output, output_all_encoded_layers=False, hw=(h_patch, w_patch))
        hidden = encoder_layers[-1] if isinstance(encoder_layers, list) else encoder_layers  # (B, N, hidden_size)

        patches = decoder.final_dense(hidden)  # (B, N, patch_area * out_channels)
        if decoder.use_sigmoid:
            patches = torch.sigmoid(patches)

        return patches, hidden

    def _patches_to_image(self, patches, h_patch, w_patch):
        """patches → image"""
        return rearrange(
            patches,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            p1=self.patch_size[0], p2=self.patch_size[1],
            h=h_patch, w=w_patch, c=self.out_channels,
        )

    # ═══════════ 训练模式: 联合前向 ═══════════

    def forward_train(self, x, input_snr, si=None, **channel_kwargs):
        """
        联合训练前向: 同时计算 L_task 和 L_ssl.

        Returns:
            x_hat: (B, C, H, W) 重建图像
            z_prime: (B, N, channel_dim) 信道输出 (用于 DriftDetector)
            L_ssl: 标量, 自监督 loss (梯度流经 LoRA)
        """
        h_in, w_in = x.shape[2], x.shape[3]
        h_patch = h_in // self.patch_size[0]
        w_patch = w_in // self.patch_size[1]

        # Step 1: Encode
        z = self._encode(x)

        # Step 2: Channel
        z_prime = self._channel_forward(z, input_snr, si=si, **channel_kwargs)

        # Step 3: Decode (获取中间表征)
        patches, hidden = self._decode_with_features(z_prime, h_patch, w_patch)

        # Step 4: TTT Head (在 Decoder Transformer 输出上做 masked prediction)
        # → 梯度可以流到 LoRA 参数 (注入在 Decoder attention 层)
        L_ssl, _ = self.ttt_head(hidden, mask_ratio=self.ttt_mask_ratio)

        # Step 5: 重建图像
        x_hat = self._patches_to_image(patches, h_patch, w_patch)

        return x_hat, z_prime, L_ssl

    # ═══════════ 普通前向 (兼容原有接口) ═══════════

    def forward(self, x, input_snr, si=None, **channel_kwargs):
        """普通前向, 仅返回重建图像 (兼容原有评估代码)."""
        h_in, w_in = x.shape[2], x.shape[3]
        h_patch = h_in // self.patch_size[0]
        w_patch = w_in // self.patch_size[1]

        z = self._encode(x)
        z_prime = self._channel_forward(z, input_snr, si=si, **channel_kwargs)
        patches = self.decoder_tran(z_prime, hw=(h_patch, w_patch))
        x_hat = self._patches_to_image(patches, h_patch, w_patch)
        return x_hat

    # ═══════════ TTT 在线推理 ═══════════

    def forward_ttt_inference(self, x, input_snr, si=None, **channel_kwargs):
        """
        测试时 TTT 推理.

        流程:
        1. 正常前向得到 z' 和 Decoder 中间表征 hidden
        2. DriftDetector 基于 z' 能量判断是否漂移
        3. 若漂移: L_ssl 在 hidden 上计算 → 梯度流经 LoRA → 更新 LoRA
        4. 回退机制: 比较更新前后 L_ssl
        5. 用 (可能更新后的) LoRA 解码
        """
        info = {"ttt_triggered": False, "ttt_steps": 0, "rolled_back": False}

        h_in, w_in = x.shape[2], x.shape[3]
        h_patch = h_in // self.patch_size[0]
        w_patch = w_in // self.patch_size[1]

        # Step 1: Encode + Channel (无梯度, 用于漂移检测和初始解码)
        with torch.no_grad():
            z = self._encode(x)
            z_prime = self._channel_forward(z, input_snr, si=si, **channel_kwargs)

        # Step 2: 漂移检测 (基于 z' 能量统计 + hidden SSL)
        with torch.no_grad():
            patches_check, hidden_check = self._decode_with_features(z_prime, h_patch, w_patch)
        should_adapt = self.drift_detector.should_adapt(
            z_prime, self.ttt_head, self.ttt_mask_ratio, hidden=hidden_check
        )

        if not should_adapt:
            # 无需更新, 直接解码
            with torch.no_grad():
                patches, _ = self._decode_with_features(z_prime, h_patch, w_patch)
                x_hat = self._patches_to_image(patches, h_patch, w_patch)
            return x_hat, info

        # Step 3: TTT 更新 (梯度从 L_ssl 流经 hidden → LoRA)
        info["ttt_triggered"] = True

        # 保存更新前的 requires_grad 状态 + LoRA + TTT Head 参数
        grad_state = {n: p.requires_grad for n, p in self.named_parameters()}
        lora_state_before = save_lora_state(self)
        ttt_head_state_before = {k: v.clone() for k, v in self.ttt_head.state_dict().items()}

        # 计算更新前的 SSL loss (用于回退比较)
        with torch.no_grad():
            patches_before, hidden_before = self._decode_with_features(z_prime, h_patch, w_patch)
            ssl_before = self.ttt_head.compute_ssl_loss(hidden_before, self.ttt_mask_ratio)
        patches_ref = patches_before.detach()  # 物理约束的固定参考

        # 冻结主干, 只更新 LoRA + TTT Head
        freeze_base(self)
        for p in self.ttt_head.parameters():
            p.requires_grad = True

        ttt_params = get_lora_params(self) + list(self.ttt_head.parameters())
        ttt_optimizer = torch.optim.Adam(ttt_params, lr=self.ttt_lr)

        # TTT 循环
        for step in range(self.ttt_steps):
            ttt_optimizer.zero_grad()

            # 前向: z' → Decoder(+LoRA) → hidden → TTT Head → L_ssl
            patches, hidden = self._decode_with_features(z_prime, h_patch, w_patch)
            L_ssl, _ = self.ttt_head(hidden, mask_ratio=self.ttt_mask_ratio)

            # 物理约束: 比较修复后 patches 与原始 patches_ref
            L_phys = physical_constraint_loss(
                patches, patches_ref,
                L=self.channel_L, a=self.channel_a, b=self.channel_b,
            )

            loss = L_ssl + self.lambda_phys * L_phys
            loss.backward()
            ttt_optimizer.step()
            info["ttt_steps"] = step + 1

        # Step 4: 回退机制
        with torch.no_grad():
            patches_after, hidden_after = self._decode_with_features(z_prime, h_patch, w_patch)
            ssl_after = self.ttt_head.compute_ssl_loss(hidden_after, self.ttt_mask_ratio)

        if ssl_after > ssl_before:
            # 更新后 SSL loss 反而变大 → 同时回退 LoRA + TTT Head
            load_lora_state(self, lora_state_before)
            self.ttt_head.load_state_dict(ttt_head_state_before)
            info["rolled_back"] = True
            with torch.no_grad():
                patches_after, _ = self._decode_with_features(z_prime, h_patch, w_patch)

        x_hat = self._patches_to_image(patches_after, h_patch, w_patch)

        # 恢复 requires_grad 状态
        for n, p in self.named_parameters():
            p.requires_grad = grad_state[n]

        return x_hat, info

    # ═══════════ 校准 ═══════════

    def calibrate_detector(self, dataloader, device, snr, si=None, **channel_kwargs):
        """
        训练后校准 DriftDetector:
        在训练/验证集上跑一遍, 收集 z', 统计能量和 SSL loss 分布.
        注意: DriftDetector 的 SSL 检查使用 Decoder 中间表征 (而非 z').
        """
        z_primes = []
        hiddens = []
        self.eval()
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (tuple, list)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)

                h_patch = x.shape[2] // self.patch_size[0]
                w_patch = x.shape[3] // self.patch_size[1]

                z = self._encode(x)
                z_prime = self._channel_forward(z, snr, si=si, **channel_kwargs)
                patches, hidden = self._decode_with_features(z_prime, h_patch, w_patch)

                z_primes.append(z_prime.cpu())
                hiddens.append(hidden.cpu())

        # 构建 (z', hidden) 联合 loader
        z_prime_tensor = torch.cat(z_primes, dim=0)
        hidden_tensor = torch.cat(hiddens, dim=0)
        dataset = torch.utils.data.TensorDataset(z_prime_tensor, hidden_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

        # 自定义校准: 能量用 z', SSL 用 hidden
        self._calibrate_detector_custom(loader)
        self.train()

    def _calibrate_detector_custom(self, loader):
        """使用 z' 做能量检测, 用 hidden 做 SSL 检测."""
        energies = []
        ssl_losses = []

        self.ttt_head.eval()
        with torch.no_grad():
            for z_prime, hidden in loader:
                # 能量统计
                energy = z_prime.pow(2).mean(dim=(-1, -2))
                energies.extend(energy.tolist())

                # SSL loss (在 hidden 上)
                loss, _ = self.ttt_head(hidden, self.ttt_mask_ratio)
                ssl_losses.append(loss.item())

        energies = torch.tensor(energies)
        self.drift_detector.train_mu_energy = energies.mean().item()
        self.drift_detector.train_sigma_energy = energies.std().item()
        self.drift_detector.tau1 = (
            self.drift_detector.train_mu_energy
            + self.drift_detector.calibration_sigma * self.drift_detector.train_sigma_energy
        )

        ssl_losses = torch.tensor(ssl_losses)
        self.drift_detector.train_mu_ssl = ssl_losses.mean().item()
        self.drift_detector.train_sigma_ssl = ssl_losses.std().item()
        self.drift_detector.tau2 = (
            self.drift_detector.train_mu_ssl
            + self.drift_detector.calibration_sigma * self.drift_detector.train_sigma_ssl
        )

        self.drift_detector._ema_mu = self.drift_detector.train_mu_energy
        self.drift_detector._ema_sigma = self.drift_detector.train_sigma_energy

        print(f"[DriftDetector] Calibrated: tau1={self.drift_detector.tau1:.4f}, tau2={self.drift_detector.tau2:.4f}")
        print(f"  Energy: mu={self.drift_detector.train_mu_energy:.4f}, sigma={self.drift_detector.train_sigma_energy:.4f}")
        print(f"  SSL:    mu={self.drift_detector.train_mu_ssl:.4f}, sigma={self.drift_detector.train_sigma_ssl:.4f}")

    # ═══════════ 参数统计 ═══════════

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_params = sum(p.numel() for p in get_lora_params(self))
        ttt_params = sum(p.numel() for p in self.ttt_head.parameters())
        print(f"[Params] Total: {total:,}, Trainable: {trainable:,}")
        print(f"  LoRA: {lora_params:,} ({lora_params / total * 100:.2f}%)")
        print(f"  TTT Head: {ttt_params:,} ({ttt_params / total * 100:.2f}%)")
        return {"total": total, "trainable": trainable, "lora": lora_params, "ttt_head": ttt_params}

    # ═══════════ 加载预训练主干 ═══════════

    def load_pretrained_backbone(self, ckpt_path):
        """从现有 checkpoint 加载主干权重 (不影响 LoRA/TTT Head).
        自动处理 LoRA 注入后的键名映射 (xxx.weight → xxx.original.weight).
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "net" in ckpt:
            state = ckpt["net"]
        elif "model_state" in ckpt:
            state = ckpt["model_state"]
        else:
            state = ckpt

        own_state = self.state_dict()
        loaded = 0
        skipped = []
        for k, v in state.items():
            target_key = k
            if k not in own_state:
                # LoRA 包装后键名: query.weight → query.original.weight
                lora_key = k.replace(".weight", ".original.weight").replace(".bias", ".original.bias")
                if lora_key in own_state:
                    target_key = lora_key
                else:
                    skipped.append(k)
                    continue
            if own_state[target_key].shape == v.shape and "lora_" not in target_key:
                own_state[target_key].copy_(v)
                loaded += 1
            else:
                skipped.append(k)

        if skipped:
            print(f"[Load] Skipped {len(skipped)} params (shape mismatch or LoRA): {skipped[:3]}...")
        print(f"[Load] Loaded {loaded}/{len(state)} parameters from {ckpt_path}")
