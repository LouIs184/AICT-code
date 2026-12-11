"""
Configuration system for AICTVer2.

Provides dataclass-based configuration loaded from YAML files,
replacing the hardcoded hyperparameters in the original 9 training scripts.
"""

from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Top-level experiment metadata."""
    name: str = "experiment"
    seed: int = 1234
    description: str = ""


@dataclass
class DataConfig:
    """Dataset and DataLoader settings."""
    reader: str = "raw"                     # "raw" | "dicom" | "proj"
    train_txt: str = "./train_img.txt"
    valid_txt: str = "./valid_img.txt"
    batch_size: int = 12
    valid_batch_size: int = 1
    num_workers: int = 8
    norm_clip_max: float = 0.28             # used by proj_reader
    hu_min: float = -1000.0                 # used by raw_reader: HU 归一化下界
    hu_max: float = 1000.0                  # used by raw_reader: HU 归一化上界
    crop_rows: int = 0                      # 投影域上下裁剪行数 (0=不裁剪, 8→112, 10→108)
    crop_cols: int = 0                      # 投影域左右裁剪列数 (0=不裁剪)
    view_shape: list = field(default_factory=lambda: [128, 512])  # 单视角形状 (H, W)
    phys_file: str = ""                     # 物理损失目标图（与输入同目录）；空=不读
    heads_json: str = ""                    # 头号 -> (a, z) 的 JSON；空=不做 per-head NF
    clip_meas: bool = False                 # 物理目标是否也 clip 到 [0, clip_max]；默认保留有符号原值
    shuffle: bool = True


@dataclass
class ModelConfig:
    """Model architecture settings."""
    name: str = "DenseUNet2d"               # model class name
    in_chl: int = 1
    out_chl: int = 1
    model_chl: int = 32
    artifact_output: bool = False   # true: 输出 (clean, artifact)，clean = x - artifact（恒等起点）
    residual_output: bool = True    # true: 全局输入→输出残差 x + f(x)；false: 直接预测 f(x)
    output_activation: str = "relu" # 输出端激活："relu" | "none"
    residual_init: bool = False     # true: 输出头近零初始化（需 residual_output=True）


@dataclass
class LossConfig:
    """Loss function weights and settings."""
    mse_weight: float = 1.0
    charbonnier_weight: float = 0.0
    ssim_weight: float = 0.0
    vgg_weight: float = 0.0
    adv_weight: float = 0.0                # GAN adversarial loss weight (>0 开启 GAN；默认关，需显式开启)
    tv_weight: float = 0.0
    deep_supervision: bool = False         # multi-scale supervision for UNet2dDeepSuperviser
    charbonnier_eps: float = 1e-3

    # ---- 自适应焦点权重 FocalMSE（见 docs/只学习简单像素矫正/HARD_REGION_OPTIMIZATION_GUIDE.md 4.3）----
    hard_weight: float = 0.0        # >0 时启用 FocalMSE（与 mse_weight 组合）
    hard_gamma: float = 1.0         # focal 指数，建议 0.5 起步，范围 0.25 ~ 2.0
    hard_wmax: float = 20.0         # 权重上限（相对均值倍数），范围 10 ~ 50
    hard_ema_decay: float = 0.0     # 误差图 EMA 平滑系数（0=不使用，0.9 左右抑制帧间抖动）

    # ---- Focal Frequency Loss（FFL，ICCV 2021，见 src/losses/focal_frequency.py）----
    ffl_weight: float = 0.0         # >0 时启用 FFL（与 mse_weight 组合，频域互补）
    ffl_alpha: float = 1.0          # 频谱权重矩阵缩放指数 alpha
    ffl_patch_factor: int = 1       # 图像切块因子（1=不切块，>1 为 patch-based FFL）
    ffl_ave_spectrum: bool = False  # 使用 minibatch 平均频谱
    ffl_log_matrix: bool = False    # 对频谱权重矩阵取对数调整
    ffl_batch_matrix: bool = False  # 用 batch 级统计归一化权重矩阵

    # ---- TMCode PBI 去伪影复合损失（移植自 TMCode/train_fbpconvnet_sino.py）----
    l1_weight: float = 0.0          # 干净图 L1 权重（同学用 0.3）
    artifact_weight: float = 0.0    # 伪影残差 L1 权重（需 model.artifact_output=true，同学用 0.1）
    fft_amp_weight: float = 0.0     # FFT 幅值 L1 权重（同学用 0.8）
    angular_weight: float = 0.0     # 沿末维梯度 L1 权重（同学用 0.8）
    sobel_weight: float = 0.0       # 多向 Sobel 梯度 L1 权重（同学用 0.3）


@dataclass
class PhysicsConfig:
    """物理一致性损失（pred -> 正向传播 -> 与目标图算 rho）。"""
    enable: bool = False
    loss_weight: float = 1e-3              # λ
    pad: int = 8                           # 传播前 reflect padding
    start_epoch: int = 5                   # 前 start_epoch 个 epoch 只训练监督项
    warmup_epochs: int = 5                 # 之后 λ 线性升到满值
    rho_clip: float = 10.0                 # ρ 截断
    normalize_by_signal: bool = True       # ρ 除以 RMS(M-GT)
    target: str = "file"                   # "file" | "gt"
    target_file: str = "proj_pbi.raw"      # target=file 时的文件名
    heads_json: str = ""                   # per-head NF 表
    nf: float = 0.1284                     # 没有 per-sample nf 时的常量
    grad_clip: float = 0.0                 # >0 时对物理项训练做梯度裁剪


@dataclass
class CorrectorConfig:
    """Frozen forward-operator corrector used by the physics loss (doc 19)."""
    enable: bool = False
    checkpoint: str = ""                   # architecture comes from this file


@dataclass
class OptimizerConfig:
    """Optimizer settings."""
    name: str = "Adam"                     # "Adam" | "AdamW" | "SophiaG"
    lr: float = 1e-4
    betas: list = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    weight_decay: float = 0.0


@dataclass
class SchedulerConfig:
    """Learning rate scheduler settings."""
    name: str = "StepLR"                   # "StepLR" | "MultiStepLR" | "CosineAnnealingLR"
    step_size: int = 2
    gamma: float = 0.95
    milestones: Optional[list] = None      # for MultiStepLR
    t_max: int = 200                       # for CosineAnnealingLR


@dataclass
class GANConfig:
    """GAN-specific settings (used when loss.adv_weight > 0)."""
    d_lr: float = 1e-4
    d_betas: list = field(default_factory=lambda: [0.5, 0.9])
    d_iter: int = 1                        # discriminator updates per generator update
    gp_weight: float = 10.0               # gradient penalty weight
    n_critic: int = 1                      # how many D updates per G update


@dataclass
class AugmentConfig:
    """Data augmentation settings."""
    name: str = ""                         # "" | "mixup" | "cutmix" | "cutmix_v2"
    mixup_alpha: float = 1.2


@dataclass
class TrainingConfig:
    """Training loop settings."""
    epochs: int = 200
    save_dir: str = "./runs/checkpoints"
    log_dir: str = "./runs/logs"
    resume: bool = False
    log_interval: int = 20                 # steps between console log
    viz_interval: int = 1                  # epochs between TensorBoard image logging
    save_interval: int = 1                 # epochs between checkpoint saves


@dataclass
class Config:
    """Top-level configuration aggregating all sub-configs."""
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    gan: GANConfig = field(default_factory=GANConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)


# ---------------------------------------------------------------------------
# Operator-correction training config (scripts/train_correction.py)
# ---------------------------------------------------------------------------


@dataclass
class CorrectionDataConfig:
    """Data settings for correction-network training."""
    train_txt: str = "./varNF_list/train_varNF_views.txt"
    valid_txt: str = "./varNF_list/valid_varNF_views.txt"
    cache_dir: str = "./cache/varNF_correction"   # contains train/ and valid/
    ref_file: str = "proj_pbi.raw"
    norm_clip_max: float = 0.16
    view_shape: list = field(default_factory=lambda: [500, 500])
    crop_rows: int = 122
    crop_cols: int = 2
    pad: int = 8                           # must match the cache's p_low pad
    heads_json: str = "./Options/varNF_heads.json"
    batch_size: int = 16
    valid_batch_size: int = 8
    num_workers: int = 8
    shuffle: bool = True


@dataclass
class CorrectionModelConfig:
    """Correction-network architecture."""
    kind: str = "unet3"                    # "unet3" | "cnn"
    widths: list = field(default_factory=lambda: [16, 32, 64])
    channels: int = 32                     # used by kind="cnn"
    scale_mode: str = "signal"             # "signal" | "none"
    s_min: float = 1e-2


@dataclass
class CorrectionConfig:
    """Top-level config for the correction network."""
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: CorrectionDataConfig = field(default_factory=CorrectionDataConfig)
    model: CorrectionModelConfig = field(default_factory=CorrectionModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# ---------------------------------------------------------------------------
# Iterative-unrolling config (scripts/build_iter_cache.py / train_iterative.py)
# ---------------------------------------------------------------------------


@dataclass
class IterativeDataConfig:
    """Data and cache settings for the iterative refinement experiment."""
    train_txt: str = "./varNF_list/train_varNF_views.txt"
    valid_txt: str = "./varNF_list/valid_varNF_views.txt"
    test_txt: str = "./varNF_list/zero_shot_19_20_views.txt"
    cache_dir: str = "./cache/varNF_iterative"
    clip_max: float = 0.16
    crop_rows: int = 122
    crop_cols: int = 2
    view_shape: list = field(default_factory=lambda: [500, 500])
    heads_json: str = "./Options/varNF_heads.json"
    s_file: str = "proj_pbi_fs_dec_blur_phase.raw"
    y_file: str = "proj_pbi_fs_dec_blur.raw"
    gt_file: str = "proj_no_pbi.raw"
    grad_band: str = "full"                # full | low | mid | high
    batch_size: int = 8
    valid_batch_size: int = 4
    num_workers: int = 8
    shuffle: bool = True


@dataclass
class ObservationConfig:
    """Deterministic observation operator (doc 23)."""
    use_focal_spot: bool = True
    focal_ratio: float = 0.01
    mtf_h: str = "./assets/mtf/mtf_h_mps.mat"
    mtf_v: str = "./assets/mtf/mtf_v_mps.mat"
    source_name: str = "mps"
    pad: int = 8


@dataclass
class IterativeModelConfig:
    """Small update network for one unrolled step."""
    kind: str = "cnn5"
    in_chl: int = 4
    channels: int = 32
    zero_init_last: bool = True
    grad_mode: str = "real"                # "real" | "zero"


@dataclass
class UnrollConfig:
    steps: int = 1


@dataclass
class RecoveryConfig:
    """Frozen feed-forward initializer."""
    config: str = "./experiments/unet_varNF_residual.yaml"
    checkpoint: str = "./runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat"


@dataclass
class IterativeConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: IterativeDataConfig = field(default_factory=IterativeDataConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    model: IterativeModelConfig = field(default_factory=IterativeModelConfig)
    unroll: UnrollConfig = field(default_factory=UnrollConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# ---------------------------------------------------------------------------
# Denoiser training config (scripts/train_denoiser.py, GPT doc 25)
# ---------------------------------------------------------------------------


@dataclass
class DenoiseDataConfig:
    """Clean-projection pairs + Gaussian noise schedule."""
    train_txt: str = "./varNF_list/train_varNF_views.txt"
    valid_txt: str = "./varNF_list/valid_varNF_views.txt"
    heads_json: str = "./Options/varNF_heads.json"
    sigma_json: str = "./runs/Denoiser_varNF/sigma_calib.json"
    clip_max: float = 0.16
    crop_rows: int = 122
    crop_cols: int = 2
    view_shape: list = field(default_factory=lambda: [500, 500])
    sigma_min: float = 0.0                 # lower edge = sigma_min * sigma_hat
    sigma_max: float = 2.0                 # upper edge = sigma_max * sigma_hat
    sigma_sampling: str = "uniform"        # "uniform" | "log"
    zero_sigma_frac: float = 0.1           # fraction of sigma=0 clean samples
    valid_sigmas: list = field(
        default_factory=lambda: [0.0, 0.5, 1.0, 2.0])   # x sigma_hat
    flat_percentile: float = 30.0          # flat-region metric definition
    batch_size: int = 8
    valid_batch_size: int = 4
    num_workers: int = 8
    shuffle: bool = True


@dataclass
class DenoiseModelConfig:
    """Two-channel U-Net denoiser."""
    kind: str = "unet2d"
    model_chl: int = 32
    zero_init_last: bool = True


@dataclass
class DenoiseConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DenoiseDataConfig = field(default_factory=DenoiseDataConfig)
    model: DenoiseModelConfig = field(default_factory=DenoiseModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# ---------------------------------------------------------------------------
# PnP iteration config (scripts/run_pnp.py, GPT doc 25)
# ---------------------------------------------------------------------------


@dataclass
class PnPDataConfig:
    list_txt: str = "./varNF_list/valid_varNF_views.txt"
    heads_json: str = "./Options/varNF_heads.json"
    y_file: str = "proj_pbi_fs_dec_blur.raw"
    clip_max: float = 0.16
    crop_rows: int = 122
    crop_cols: int = 2
    view_shape: list = field(default_factory=lambda: [500, 500])
    batch_size: int = 1
    num_workers: int = 2


@dataclass
class PnPIterationConfig:
    """Alternating data step + frozen denoiser."""
    steps: int = 3
    data_step: str = "gn"                  # "gn" | "plain" | "mid"
    do_phys: bool = True
    do_denoise: bool = True
    use_line_search: bool = True
    damping_rel: float = 1.0e-3            # lambda / mean eigenvalue of J^T J
    cg_iters: int = 10
    step_grid: list = field(
        default_factory=lambda: [0.0, 0.0005, 0.001, 0.002, 0.004, 0.008,
                                 0.016])
    fixed_step: float = 0.001              # used when use_line_search=false
    mid_step: float = 0.032                # mid-band absolute step (doc 23)
    band_f_lo: float = 1.0 / 32.0
    band_f_hi: float = 1.0 / 8.0
    band_tau: float = 0.005
    sigma: float = 0.0                     # absolute; >0 overrides sigma_rel
    sigma_rel: float = 1.0                 # x sigma_hat from the denoiser ckpt
    flat_percentile: float = 30.0          # flat-region definition for metrics


@dataclass
class PnPDenoiseConfig:
    checkpoint: str = "./runs/Denoiser_varNF/checkpoints/best.dat"


@dataclass
class PnPConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: PnPDataConfig = field(default_factory=PnPDataConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    denoise: PnPDenoiseConfig = field(default_factory=PnPDenoiseConfig)
    pnp: PnPIterationConfig = field(default_factory=PnPIterationConfig)


# ---------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------

def _merge_dict_into_dataclass(dc, data: dict):
    """Recursively merge keys from *data* into a (possibly nested) dataclass *dc*."""
    for key, val in data.items():
        if not hasattr(dc, key):
            continue
        current = getattr(dc, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(val, dict):
            _merge_dict_into_dataclass(current, val)
        else:
            setattr(dc, key, val)


def load_config(path: str) -> Config:
    """
    Load a YAML configuration file and return a :class:`Config` instance.

    Only keys that exist on the dataclasses are applied — unknown keys are
    silently ignored, so adding comments in YAML is safe.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return Config()

    cfg = Config()
    _merge_dict_into_dataclass(cfg, raw)
    return cfg


def load_correction_config(path: str) -> CorrectionConfig:
    """Load a YAML config for the correction-network trainer."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = CorrectionConfig()
    if raw is not None:
        _merge_dict_into_dataclass(cfg, raw)
    return cfg


def load_iterative_config(path: str) -> IterativeConfig:
    """Load a YAML config for the iterative-unrolling trainer."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = IterativeConfig()
    if raw is not None:
        _merge_dict_into_dataclass(cfg, raw)
    return cfg


def load_denoise_config(path: str) -> DenoiseConfig:
    """Load a YAML config for the PnP denoiser trainer."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = DenoiseConfig()
    if raw is not None:
        _merge_dict_into_dataclass(cfg, raw)
    return cfg


def load_pnp_config(path: str) -> PnPConfig:
    """Load a YAML config for the PnP alternating iteration."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = PnPConfig()
    if raw is not None:
        _merge_dict_into_dataclass(cfg, raw)
    return cfg


def save_config(cfg: Config, path: str):
    """Serialize *cfg* to YAML."""
    d = asdict(cfg)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(d, f, default_flow_style=False, sort_keys=False)
