# -*- coding: utf-8 -*-
"""
第5章 TTT 在线适应 - 超参数集中管理
"""

# ─── LoRA Adapter ───
LORA_RANK = 4            # LoRA 秩 r
LORA_ALPHA = 8.0         # LoRA scaling factor (通常 = 2*r)
LORA_TARGETS = ["query", "key", "value"]  # 注入哪些 Linear 层

# ─── TTT Head (Masked Prediction) ───
TTT_HIDDEN_DIM = 256     # TTT Head 隐层维度
TTT_MASK_RATIO = 0.5     # mask 比例
TTT_STEPS = 3            # TTT 在线更新步数
TTT_LR = 1e-4            # TTT 在线学习率

# ─── Drift Detector ───
DRIFT_ENERGY_TAU1 = None  # 第一层能量阈值 (训练后自动计算: mu + 2*sigma)
DRIFT_SSL_TAU2 = None     # 第二层 SSL 阈值 (训练后自动计算)
DRIFT_CALIBRATION_SIGMA = 2.0  # 阈值 = mu + k * sigma

# ─── Loss 权重 ───
LAMBDA_SSL = 0.1         # 训练时 L_ssl 权重
LAMBDA_PHYS = 0.01       # L_phys 权重
LAMBDA_MS_SSIM = 0.1     # MS-SSIM loss 权重

# ─── 模型默认参数 (与现有 train.py 对齐) ───
DEFAULT_PATCH_SIZE = (8, 8)
DEFAULT_IN_CHANNELS = 3
DEFAULT_OUT_CHANNELS = 3
DEFAULT_HIDDEN_SIZE = 512
DEFAULT_NUM_LAYERS = 8
DEFAULT_NUM_HEADS = 8
DEFAULT_INTERMEDIATE_SIZE = 2048
DEFAULT_CHANNEL_DIM = 24
DEFAULT_IMAGE_SIZE = 128

# ─── 信道默认参数 ───
DEFAULT_SNR_MIN = 0.0
DEFAULT_SNR_MAX = 25.0
DEFAULT_SI = 0.25
DEFAULT_L = 1.0          # 传播距离 (m)
DEFAULT_A = 0.114        # 吸收系数
DEFAULT_B = 0.037        # 散射系数
