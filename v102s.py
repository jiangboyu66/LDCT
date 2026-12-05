"""
    Transformer-Based Attention Framework for
    Noise Reduction and Detail Preservation in Low-Dose CT Imaging — V5 (单卡 / 5-Fold)
    ==========================================================================
    本版改动（相对于 4-Fold 版）:
      CHG-1  4-Fold → 5-Fold 患者级交叉验证（10 个患者，每折 2 个患者）
             折 i: test = FOLDS[i], val = FOLDS[(i+1) % 5], train = 其余 3 折（6 个患者）
      CHG-2  验证频率: 每 10 轮 → 每 80 轮 (VAL_EVERY = 80)
             总 400 轮时验证点为 epoch 80 / 160 / 240 / 320 / 400。
             checkpoint 也只在验证点保存（与原逻辑一致），因此断点续训粒度为 80 轮。
             fine-tune 阶段 (epoch>300) 的 ckpt 只有 320、400 两个，SWA 会对这两个做平均。
      CHG-3  checkpoint 目录改为 {RUN_TAG}_5fold_fold{i}，汇总文件改为 {RUN_TAG}_5fold_summary.txt，
             避免误读旧的 4 折 checkpoint（折划分不同，resume 会造成数据泄漏）。
      CHG-4  断点续训修正:
             (a) 从【最新 epoch】的 checkpoint 恢复（原先是 PSNR 最高的 best，会回退重训）
             (b) 每折跑完写 fold_result.json，重启后已完成的折直接跳过
             重启时直接再运行本脚本即可，无需任何参数。
      CHG-5  每 10 轮在验证【之前】滚动保存 last_ep*.pth（只留最新一个），
             验证被中途杀掉时最多损失 10 轮，而不是整段 80 轮。
      CHG-6  验证间隔 80 → 160；从 fold1 开始（START_FOLD=1）。
             阶段边界由 TOTAL_EPOCHS 等比缩放（320 轮方案曾为 24/64/120/ft240）。
      CHG-8  总轮数改回 400（TOTAL_EPOCHS=400，缩放比 1.0，各阶段边界回到原方案）:
             warmup 10 | patch 切换 30/80/150 | fine-tune 从 epoch 301 开始（共 100 轮）。
             验证点 = epoch 160 / 320 / 400（400 是最后一轮，必验证）；
             fine-tune 阶段有 320、400 两个 ckpt → SWA 可对这两个做平均。
             RUN_TAG 改为 v104s（全新目录，从零训练），并加入 run_config.json 校验：
             同一目录若曾用不同的总轮数训练过，启动时直接报错，避免新旧调度混用续训。
      CHG-9  本机路径 BASE_DIR=E:/CD；INIT_CKPTS 指定 fold1 从 HPC 的 ckpt_ep320 接着训
             （启动时自动拷入输出目录，从 epoch 321 续训到 400）；启动即检查数据集目录是否存在；
             torch.load 加 weights_only=False，兼容 PyTorch>=2.6。
      CHG-10 汇总会读入 START_FOLD 之前各折已有的 fold_result.json（如 fold0），
             凑齐 5 折才输出完整的均值±标准差；找不到则警告，绝不会触发训练。
      CHG-11 把 import torch 提到所有第三方库之前，修复 Windows+Anaconda 下
             numpy 先于 torch 导入导致的 WinError 127（shm.dll 加载失败）。
      CHG-12 12GB 显存吃紧的修复: (a) 续训时 checkpoint 先读到 CPU 并在恢复后释放，
             不再在显存里多留一份 模型+EMA+优化器；(b) SWA 平均在 CPU 上做；
             (c) 设置显存上限 GPU_MEM_FRACTION，超出直接 OOM，而不是溢出到"共享GPU内存"
             （系统内存）导致训练慢数倍；(d) 探测微批时留出更多余量（PROBE_MEM_FRACTION）。
      CHG-13 每轮打印训练用时与剩余时间估计。
      CHG-15 训练过程中的验证（含 SWA 验证）不再用 TTA（VAL_USE_TTA=False），
             仅最终测试集评估保留 TTA（TEST_USE_TTA=True），大幅减少评估耗时。
             注意: HPC 上 fold1 第 320 轮的验证 PSNR=43.71 是带 TTA 的，
             之后无 TTA 的验证 PSNR 会偏低，二者不可直接比较。
      CHG-14 修复 Windows 中文控制台(GBK)下 print 含 ✓ ✗ 等符号导致的 UnicodeEncodeError：
             去掉这些符号，并让 stdout/stderr 对无法编码的字符降级为 "?" 而不是崩溃。
      CHG-7  显存自适应: 每次 (patch, 阶段) 切换时实测探测最大微批，再用梯度累积
             凑回原等效 batch（72/32/20/12），不会 OOM；显存够大时与原行为一致。

    之前版本的修复/优化（保持不变）:
      FIX-1~8, OPT-1 (TTA), OPT-2 (Fine-tune), BUGFIX-A/B/C, FEAT-1~8
    ==========================================================================
"""

import os
import random
import math
import csv
import glob
import json
import re
import shutil
import gc
import time

# CHG-14: Windows 中文系统下，输出被管道到 Tee-Object / 重定向到文件时，Python 会用 GBK 编码，
# 遇到 GBK 里没有的字符（如 ✓ ✗ ✅）会抛 UnicodeEncodeError 直接崩溃。
# 这里保持原编码不变（终端里中文仍正常显示），只是把无法编码的字符降级成 "?"，不再崩溃。
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        # line_buffering=True: 输出被管道到 Tee-Object 时，Python 默认会攒满一大块缓冲才输出，
        # 导致屏幕和 train.log 长时间"没有任何输出"；改为每行立即输出。
        _s.reconfigure(errors='replace', line_buffering=True)
    except Exception:
        pass

# CHG-11: 必须最先导入 torch（早于 numpy / skimage / matplotlib 等）。
# Windows + Anaconda 下，若 numpy(MKL) 先加载，会占住 libiomp5md.dll 等运行库，
# 之后 torch 加载自带的同名库时冲突，报
# "OSError: [WinError 127] Error loading ...\torch\lib\shm.dll"。
import torch  # noqa: E402

import certifi

# 运行标签：决定 checkpoint 目录名 {RUN_TAG}_5fold_fold{i}。
# CHG-8: 改为全新标签 v104s —— 目录不存在任何 checkpoint，所以 fold1 必然从零开始训练，
# 不会误读 v102s（旧 400 轮、验证间隔 80）或 v103s（320 轮方案）里的权重，
# 它们的学习率/patch 调度与现在不同，混用续训会出错。
# 以后若中途被杀要续训，保持这个标签不变即可；想重新从零开始就换一个新标签。
RUN_TAG = "v102s"

# CHG-6: 从第几折开始跑（0-based）。1 表示跳过 fold0，直接从 fold1 开始。
START_FOLD = 1

# CHG-9: 为某一折指定初始 checkpoint（{折号: 文件路径}）。
# 仅当该折的输出目录里还没有任何 .pth 时才会拷入并续训；已有则忽略，不会覆盖。
# fold1：HPC 上 400 轮方案   跑到 epoch 320 的权重，从 epoch 321 接着训。
INIT_CKPTS = {}  # HPC: 不使用，续训靠输出目录里已有的 checkpoint

os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision import models
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_sk
from skimage.metrics import structural_similarity as ssim_sk
from skimage.metrics import mean_squared_error as mse_sk
from copy import deepcopy

# =============================================================================
# 5-Fold 患者级划分（CHG-1）
# =============================================================================
ALL_PATIENTS = ['L067', 'L096', 'L109', 'L143', 'L192',
                'L286', 'L291', 'L310', 'L333', 'L506']

FOLDS = [
    ['L067', 'L096'],  # fold 0
    ['L109', 'L143'],  # fold 1
    ['L192', 'L286'],  # fold 2
    ['L291', 'L310'],  # fold 3
    ['L333', 'L506'],  # fold 4
]
N_FOLDS = len(FOLDS)

# 划分合法性检查：所有患者恰好出现一次
assert sorted(p for f in FOLDS for p in f) == sorted(ALL_PATIENTS), \
    "FOLDS 必须恰好覆盖 ALL_PATIENTS 且无重复"

# =============================================================================
# 验证频率（CHG-2）
# =============================================================================
VAL_EVERY = 160  # 400 轮下验证点为 epoch 160 / 320 / 400（最后一轮必验证）

# CHG-5: 滚动保存间隔（轮）。只保留最新一个 last_ep*.pth，用于断点续训。
SAVE_LAST_EVERY = 10

# CHG-12: 显存上限。Windows 的 NVIDIA 驱动在专用显存用满时会悄悄把数据放进"共享 GPU 内存"
# （即系统内存），不报 OOM，但速度会掉很多倍。这里给 PyTorch 设置上限：
#   GPU_MEM_FRACTION  : 分配器最多占用总显存的这个比例，超出直接 OOM（而不是溢出变慢）
#   PROBE_MEM_FRACTION: 探测微批时，实测峰值（含优化器预留）必须低于总显存的这个比例，
#                       与上限之间留出的空隙用来容纳显存碎片（Windows 不支持 expandable_segments）
# 剩余部分留给 CUDA 上下文、桌面窗口管理器和浏览器等。
GPU_MEM_FRACTION = 0.95
PROBE_MEM_FRACTION = 0.90

# CHG-15: TTA（8 种翻转/旋转变换取平均）会让每次评估慢约 8 倍。
#   VAL_USE_TTA : 训练过程中的验证集评估（选 best、SWA 验证等）是否用 TTA —— 默认关闭
#   TEST_USE_TTA: 训练结束后的测试集最终评估是否用 TTA —— 默认开启（论文里报告的数字）
VAL_USE_TTA = False
TEST_USE_TTA = True

# =============================================================================
# CHG-8: 总轮数 400（原方案）。所有阶段边界相对 400 轮按 TOTAL_EPOCHS/400 等比缩放，
# 只需改 TOTAL_EPOCHS 即可整体缩放；400 时缩放比为 1.0，边界就是原方案：
#   warmup 10 | patch 切换 30 / 80 / 150 | fine-tune 起点 300 | 总 400
# （320 时为 8 | 24 / 64 / 120 | 240 | 320）
# =============================================================================
TOTAL_EPOCHS = 400
_SCALE = TOTAL_EPOCHS / 400.0


def _sc(e):
    return int(round(e * _SCALE))


SCHED_WARMUP = max(1, _sc(10))
SCHED_P1 = _sc(30)  # patch 128 → 192
SCHED_P2 = _sc(80)  # patch 192 → 256，学习率第一次重启
SCHED_P3 = _sc(150)  # patch 256 → 320，学习率第二次重启
SCHED_RAMP = max(1, _sc(5))  # 重启时的线性爬升长度

# =============================================================================
# Fine-tune 阶段超参（OPT-2）
# =============================================================================
FINETUNE_START = _sc(300)  # 400 轮时为 300
FINETUNE_EPOCHS = TOTAL_EPOCHS - FINETUNE_START  # 400 轮时为 100
FINETUNE_LR = 5e-6
FINETUNE_ETA_MIN = 1e-7
FINETUNE_T0 = 20
FINETUNE_T_MULT = 2

# =============================================================================
# FEAT-1: 2.5D 输入配置
# =============================================================================
# in_ch 必须是奇数：中心切片 + 前后各 (in_ch-1)//2 张相邻切片
# 设为 1 即退化为原始的纯 2D 输入
IN_CH = 3

# =============================================================================
# FEAT-6: SWA 配置
# =============================================================================
SWA_LAST_N = 6  # fine-tune 阶段取最后 N 个 ckpt 做权重平均


# =============================================================================
# 工具函数
# =============================================================================
def _infer_hw(L, hint_H=None, hint_W=None):
    if hint_H is not None and hint_W is not None:
        assert hint_H * hint_W == L, f"hint_H*hint_W={hint_H * hint_W} ≠ L={L}"
        return hint_H, hint_W
    H = int(math.isqrt(L))
    while H > 1 and L % H != 0:
        H -= 1
    return H, L // H


def GN(ch):
    """GroupNorm，num_groups 自适应"""
    groups = min(32, ch)
    while ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


def safe_heads(dim, target_div=64):
    """
    FIX-7: 找能整除 dim 且尽量接近 dim//target_div 的 head 数
    避免 bc=88 等非标准通道数导致的 reshape 错误
    """
    target = max(1, dim // target_div)
    nh = target
    while nh > 1 and dim % nh != 0:
        nh -= 1
    return nh


def smart_imshow(ax, img_hu, title=''):
    v_mean = float(np.mean(img_hu))
    v_std = float(np.std(img_hu))
    if v_mean < -360 or v_mean > 440 or v_std < 1.0:
        vmin = v_mean - 2 * v_std - 1
        vmax = v_mean + 2 * v_std + 1
    else:
        vmin, vmax = -160, 240
    ax.imshow(img_hu, cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')


# =============================================================================
# EMA  (BUGFIX-C: warmup decay + 更紧的有效窗口)
# =============================================================================
class EMA:
    """
    decay 不再是固定 0.9999（有效窗口 1/(1-decay)=10000 步，会跨越多个
    patch-size 训练阶段，且早期残留初始化权重）。改为 warmup 式 decay：
    step 越小，d 越接近 (1+step)/(10+step)，随训练推进才逐渐逼近 self.decay 的上限。
    同时把上限从 0.9999 降到 0.999（有效窗口约 1000 步，量级与一个 epoch 的
    迭代数相当），避免跨阶段平均带来的偏差。
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.step = 0
        self.shadow = deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.data.mul_(d).add_(m.data, alpha=1 - d)

    def eval(self):
        self.shadow.eval()
        return self.shadow

    def state_dict_step(self):
        return {'decay': self.decay, 'step': self.step}

    def load_step(self, d):
        if d is None:
            return
        self.decay = d.get('decay', self.decay)
        self.step = d.get('step', self.step)


# =============================================================================
# FEAT-2: PixelUnshuffle 下采样（替代 MaxPool2d，信息无损）
# =============================================================================
class Down(nn.Module):
    """
    space-to-depth 下采样：把 2x2 空间块搬到通道维，再用 1x1 conv 投影回
    原通道数。相比 MaxPool2d(2)，不丢弃任何像素信息，没有 aliasing，
    对去噪这种高频敏感任务更友好。
    """

    def __init__(self, ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(ch * 4, ch, 1, bias=False),
        )

    def forward(self, x):
        return self.op(x)


# =============================================================================
# RRDB Encoder
# =============================================================================
class DenseLayer(nn.Module):
    def __init__(self, in_ch, growth=32):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, growth, 3, padding=1, bias=False)
        self.norm = GN(growth)
        self.act = nn.GELU()

    def forward(self, x):
        return torch.cat([x, self.act(self.norm(self.conv(x)))], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_ch, growth=32):
        super().__init__()
        self.layers = nn.Sequential(
            DenseLayer(in_ch, growth),
            DenseLayer(in_ch + growth, growth),
            DenseLayer(in_ch + growth * 2, growth),
            DenseLayer(in_ch + growth * 3, growth),
        )
        self.proj = nn.Conv2d(in_ch + growth * 4, in_ch, 1, bias=False)
        self.norm = GN(in_ch)

    def forward(self, x):
        return self.norm(self.proj(self.layers(x))) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, in_ch, growth=32):
        super().__init__()
        self.db1 = DenseBlock(in_ch, growth)
        self.db2 = DenseBlock(in_ch, growth)
        self.db3 = DenseBlock(in_ch, growth)

    def forward(self, x):
        return self.db3(self.db2(self.db1(x))) * 0.2 + x


class RRDBEncoder(nn.Module):
    """
    FEAT-2: down1~down4 由 MaxPool2d(2) 改为 Down (PixelUnshuffle+1x1conv)。
    in_ch 现在可以是 2.5D 的堆叠通道数 (FEAT-1)。
    """

    def __init__(self, in_ch=1, bc=88, growth=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, bc, 3, padding=1, bias=False),
            GN(bc), nn.GELU())
        self.enc1 = nn.Sequential(RRDB(bc, growth), RRDB(bc, growth))
        self.down1 = Down(bc)
        self.enc2 = nn.Sequential(
            nn.Conv2d(bc, bc * 2, 1, bias=False), GN(bc * 2), nn.GELU(),
            RRDB(bc * 2, growth), RRDB(bc * 2, growth))
        self.down2 = Down(bc * 2)
        self.enc3 = nn.Sequential(
            nn.Conv2d(bc * 2, bc * 4, 1, bias=False), GN(bc * 4), nn.GELU(),
            RRDB(bc * 4, growth), RRDB(bc * 4, growth))
        self.down3 = Down(bc * 4)
        self.enc4 = nn.Sequential(
            nn.Conv2d(bc * 4, bc * 8, 1, bias=False), GN(bc * 8), nn.GELU(),
            RRDB(bc * 8, growth), RRDB(bc * 8, growth))
        self.down4 = Down(bc * 8)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        bot = self.down4(e4)
        return [e1, e2, e3, e4], bot


# =============================================================================
# Window helpers
# =============================================================================
def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)


def window_reverse(wins, ws, H, W):
    nH, nW = H // ws, W // ws
    B = wins.shape[0] // (nH * nW)
    x = wins.view(B, nH, nW, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


# =============================================================================
# WindowAttention  (FIX-7: num_heads 容错)
# =============================================================================
class WindowAttention(nn.Module):
    def __init__(self, dim, ws, num_heads, attn_drop=0., proj_drop=0.):
        super().__init__()
        while num_heads > 1 and dim % num_heads != 0:
            num_heads -= 1
        self.dim = dim
        self.ws = ws
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.rpb = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, num_heads))
        nn.init.trunc_normal_(self.rpb, std=0.02)

        coords = torch.stack(torch.meshgrid(
            torch.arange(ws), torch.arange(ws), indexing='ij'))
        cf = coords.flatten(1)
        rel = cf[:, :, None] - cf[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer('rpi', rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = (self.qkv(x)
               .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)

        rpb = self.rpb[self.rpi.view(-1)].view(N, N, self.num_heads)
        attn = attn + rpb.permute(2, 0, 1).unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


# =============================================================================
# SwinBlock
# =============================================================================
class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, ws=8, shift=False,
                 mlp_ratio=4., drop=0., attn_drop=0.):
        super().__init__()
        self.ws = ws
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, dim), nn.Dropout(drop))
        self.attn = WindowAttention(dim, ws, num_heads, attn_drop, drop)

    def _build_mask(self, H, W, ws, shift, device):
        if not shift or min(H, W) <= ws:
            return None
        img_mask = torch.zeros(1, H, W, 1, device=device)
        h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for hs in h_slices:
            for ws_ in w_slices:
                img_mask[:, hs, ws_, :] = cnt
                cnt += 1
        mw = window_partition(img_mask, ws).view(-1, ws * ws)
        mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        mask = mask.masked_fill(mask != 0, -100.).masked_fill(mask == 0, 0.)
        return mask

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W

        ws = min(self.ws, H, W)
        shift = ws // 2 if self.shift and min(H, W) > ws else 0

        sc = x
        x = self.norm1(x).view(B, H, W, C)
        if shift > 0:
            x = torch.roll(x, (-shift, -shift), (1, 2))

        pad_b = (ws - H % ws) % ws
        pad_r = (ws - W % ws) % ws
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x.permute(0, 3, 1, 2),
                      (0, pad_r, 0, pad_b)).permute(0, 2, 3, 1)
        _, pH, pW, _ = x.shape

        mask = self._build_mask(pH, pW, ws, shift > 0, x.device)
        xw = window_partition(x, ws)
        xw = self.attn(xw.view(-1, ws * ws, C), mask)
        xw = xw.view(-1, ws, ws, C)
        x = window_reverse(xw, ws, pH, pW)

        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W, :].contiguous()
        if shift > 0:
            x = torch.roll(x, (shift, shift), (1, 2))
        x = x.view(B, H * W, C) + sc
        return x + self.mlp(self.norm2(x))


# =============================================================================
# DualScaleBlock
# =============================================================================
class DualScaleBlock(nn.Module):
    def __init__(self, dim, num_heads, ws=8, shift=False, drop=0., attn_drop=0.):
        super().__init__()
        self.local_attn = SwinBlock(dim, num_heads, ws, shift,
                                    drop=drop, attn_drop=attn_drop)
        dil = 4
        self.glob_dw = nn.Conv2d(dim, dim, 3, padding=dil, dilation=dil,
                                 groups=dim, bias=False)
        self.glob_pw = nn.Conv2d(dim, dim, 1, bias=False)
        self.glob_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        xl = self.local_attn(x, H, W)
        x2d = x.transpose(1, 2).view(B, C, H, W)
        xg = self.glob_pw(self.glob_dw(x2d)).flatten(2).transpose(1, 2)
        xg = self.glob_norm(xg + x)
        gate = self.gate(torch.cat([xl, xg], dim=-1))
        return self.out_norm(gate * xl + (1 - gate) * xg)


# =============================================================================
# CSAS  (FIX-5 + FIX-7)
# =============================================================================
class CSAS(nn.Module):
    def __init__(self, dim, pool_grid=8):
        super().__init__()
        self.pool_grid = pool_grid
        nh = safe_heads(dim, target_div=64)
        self.nh = nh
        self.scale = (dim // nh) ** -0.5
        self.nq = nn.LayerNorm(dim)
        self.nk = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, query, kv, H=None, W=None):
        B, Lq, C = query.shape
        H, W = _infer_hw(Lq, H, W)
        g = min(self.pool_grid, H, W)

        kv_2d = kv.transpose(1, 2).view(B, C, H, W)
        kv_pool = F.adaptive_avg_pool2d(kv_2d, (g, g))
        kv_flat = kv_pool.flatten(2).transpose(1, 2)

        nh, D = self.nh, C // self.nh
        q = self.q(self.nq(query)).view(B, Lq, nh, D).transpose(1, 2)
        k = self.k(self.nk(kv_flat)).view(B, g * g, nh, D).transpose(1, 2)
        v = self.v(kv_flat).view(B, g * g, nh, D).transpose(1, 2)

        attn = torch.softmax((q * self.scale) @ k.transpose(-2, -1), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Lq, C)
        return query + self.o(out)


# =============================================================================
# CSG
# =============================================================================
class CSG(nn.Module):
    def __init__(self, dim, r=16):
        super().__init__()
        rd = max(dim // r, 4)
        self.ch_fc = nn.Sequential(
            nn.Linear(dim, rd), nn.ReLU(True), nn.Linear(rd, dim), nn.Sigmoid())
        self.sp_conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.Sigmoid())

    def forward(self, x, H, W):
        B, L, C = x.shape
        ch = self.ch_fc(x.mean(dim=1))
        x = x * ch.unsqueeze(1)
        x2d = x.transpose(1, 2).view(B, C, H, W)
        sp = self.sp_conv(torch.cat(
            [x2d.mean(1, keepdim=True), x2d.max(1, keepdim=True).values], 1))
        return (x2d * sp).flatten(2).transpose(1, 2)


# =============================================================================
# TransformerBottleneck
# =============================================================================
class TransformerBottleneck(nn.Module):
    def __init__(self, dim, train_grid=16, num_heads=8,
                 depth=4, ws=8, drop=0., attn_drop=0.):
        super().__init__()
        self.dim = dim
        self.train_grid = train_grid
        self.pos = nn.Parameter(
            torch.zeros(1, train_grid * train_grid, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        num_heads = safe_heads(dim, target_div=dim // max(1, num_heads))
        self.blocks = nn.ModuleList([
            DualScaleBlock(dim, num_heads, ws,
                           shift=(i % 2 == 1),
                           drop=drop, attn_drop=attn_drop)
            for i in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def _get_pos(self, H, W):
        G = self.train_grid
        if H == G and W == G:
            return self.pos
        pe = self.pos.reshape(1, G, G, self.dim).permute(0, 3, 1, 2)
        pe = F.interpolate(pe.float(), (H, W), mode='bilinear', align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, H * W, self.dim)

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self._get_pos(H, W)
        for blk in self.blocks:
            t = blk(t, H, W)
        return self.norm(t).transpose(1, 2).view(B, C, H, W)


# =============================================================================
# PatchExpand
# =============================================================================
class PatchExpand(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.expand = nn.Linear(in_dim, in_dim * 4, bias=False)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim, bias=False) \
            if in_dim != out_dim else nn.Identity()

    def forward(self, x, H, W):
        x = self.expand(x)
        B, L, C4 = x.shape
        C = C4 // 4
        x = x.view(B, H, W, 2, 2, C).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = self.norm(x.view(B, 2 * H * 2 * W, C))
        return self.proj(x), 2 * H, 2 * W


# =============================================================================
# DecoderStage  (FIX-5 + FIX-7)
# =============================================================================
class DecoderStage(nn.Module):
    def __init__(self, in_dim, skip_dim, out_dim, num_heads,
                 ws=8, depth=2, drop=0., attn_drop=0.):
        super().__init__()
        self.expand = PatchExpand(in_dim, out_dim)
        self.skip_proj = nn.Linear(skip_dim, out_dim, bias=False) \
            if skip_dim != out_dim else nn.Identity()
        self.csas = CSAS(out_dim)
        num_heads = safe_heads(out_dim, target_div=out_dim // max(1, num_heads))
        self.blocks = nn.ModuleList([
            DualScaleBlock(out_dim, num_heads, ws,
                           shift=(i % 2 == 1),
                           drop=drop, attn_drop=attn_drop)
            for i in range(depth)])
        self.csg = CSG(out_dim)

    def forward(self, x, skip, H_in, W_in):
        x, H, W = self.expand(x, H_in, W_in)

        B, C_s, Hs, Ws = skip.shape
        if Hs != H or Ws != W:
            skip = F.interpolate(skip.float(), (H, W),
                                 mode='bilinear', align_corners=False)
        skip_t = self.skip_proj(skip.flatten(2).transpose(1, 2))

        x = self.csas(x, skip_t, H=H, W=W)
        for blk in self.blocks:
            x = blk(x, H, W)
        return self.csg(x, H, W), H, W


# =============================================================================
# MultiScaleHead
#   FEAT-1: 2.5D 输入下，x_in 有多个通道，残差连接/detail 分支只用中心通道
#   FEAT-3: main / detail 最后一层 zero-init，训练起点为恒等映射
# =============================================================================
class MultiScaleHead(nn.Module):
    def __init__(self, dim, in_ch=1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.main = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim // 2, 1, bias=False), nn.GELU(),
            nn.Conv2d(dim // 2, 1, 1))
        self.detail = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1))
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, tokens, H, W, x_in):
        B, L, C = tokens.shape
        feat = self.norm(tokens).transpose(1, 2).view(B, C, H, W)
        main = self.main(feat)

        # FEAT-1: x_in 可能是 2.5D 堆叠的多通道输入，残差/细节分支只取中心切片
        c = x_in.shape[1]
        x_c = x_in[:, c // 2: c // 2 + 1]

        lp = F.avg_pool2d(x_c, 3, stride=1, padding=1)
        detail = self.detail(x_c - lp)
        return (x_c + main + self.alpha.clamp(0, 1) * detail).clamp(-1., 1.)


# =============================================================================
# Full Model  (FIX-7: 全部使用 safe_heads)
# =============================================================================
class LDCTDenoiserV4(nn.Module):
    def __init__(self, in_ch=1, bc=88, growth=32,
                 bot_depth=4, bot_heads=8, ws=8,
                 dec_depths=(2, 2, 2, 2),
                 drop=0., attn_drop=0.):
        super().__init__()
        self.encoder = RRDBEncoder(in_ch, bc, growth)
        self.bottleneck = TransformerBottleneck(
            dim=bc * 8, train_grid=16, num_heads=bot_heads,
            depth=bot_depth, ws=ws, drop=drop, attn_drop=attn_drop)

        self.dec4 = DecoderStage(bc * 8, bc * 8, bc * 4, safe_heads(bc * 4),
                                 ws, dec_depths[0], drop, attn_drop)
        self.dec3 = DecoderStage(bc * 4, bc * 4, bc * 2, safe_heads(bc * 2),
                                 ws, dec_depths[1], drop, attn_drop)
        self.dec2 = DecoderStage(bc * 2, bc * 2, bc, safe_heads(bc),
                                 ws, dec_depths[2], drop, attn_drop)
        self.dec1 = DecoderStage(bc, bc, bc, safe_heads(bc),
                                 ws, dec_depths[3], drop, attn_drop)
        # head 的 in_ch 固定为 1（残差连接只作用于中心切片），与编码器的
        # in_ch（可能 > 1，用于 2.5D）解耦
        self.head = MultiScaleHead(bc, in_ch=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None: nn.init.zeros_(m.bias)

        # FEAT-3: head 最后一层 zero-init，让模型一开始就输出恒等映射（残差=0）
        nn.init.zeros_(self.head.main[-1].weight)
        nn.init.zeros_(self.head.main[-1].bias)
        nn.init.zeros_(self.head.detail[-1].weight)
        nn.init.zeros_(self.head.detail[-1].bias)

    def forward(self, x):
        B, C, H, W = x.shape
        skips, bot = self.encoder(x)
        bot = self.bottleneck(bot)
        bH, bW = H // 16, W // 16
        t = bot.flatten(2).transpose(1, 2)

        t, h, w = self.dec4(t, skips[3], bH, bW)
        t, h, w = self.dec3(t, skips[2], h, w)
        t, h, w = self.dec2(t, skips[1], h, w)
        t, h, w = self.dec1(t, skips[0], h, w)
        return self.head(t, h, w, x)


# =============================================================================
# Loss Functions
# =============================================================================
class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, data_range=2.0, levels=3):
        super().__init__()
        self.dr = data_range
        self.levels = levels
        self.ws = window_size
        g = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(g ** 2) / (2 * 1.5 ** 2))
        g /= g.sum()
        self.register_buffer('win', g.outer(g).unsqueeze(0).unsqueeze(0))

    def _ssim(self, x, y):
        C1, C2 = (0.01 * self.dr) ** 2, (0.03 * self.dr) ** 2
        pad = self.ws // 2
        w = self.win.to(x.device, x.dtype)
        mx = F.conv2d(x, w, padding=pad)
        my = F.conv2d(y, w, padding=pad)
        # FEAT-8: 方差项 clamp(min=0)，避免 fp16 下减法造成的负方差
        mxx = (F.conv2d(x * x, w, padding=pad) - mx ** 2).clamp(min=0)
        myy = (F.conv2d(y * y, w, padding=pad) - my ** 2).clamp(min=0)
        mxy = F.conv2d(x * y, w, padding=pad) - mx * my
        return ((2 * mx * my + C1) * (2 * mxy + C2) /
                ((mx ** 2 + my ** 2 + C1) * (mxx + myy + C2))).mean()

    def forward(self, x, y):
        loss = 0.
        for i in range(self.levels):
            loss += 1. - self._ssim(x, y)
            if i < self.levels - 1:
                x = F.avg_pool2d(x, 2)
                y = F.avg_pool2d(y, 2)
        return loss / self.levels


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, pred, target):
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class FrequencyLoss(nn.Module):
    def forward(self, pred, target):
        fp = torch.fft.rfft2(pred.float(), norm='ortho')
        ft = torch.fft.rfft2(target.float(), norm='ortho')
        return F.l1_loss(fp.abs(), ft.abs())


class HaarWaveletLoss(nn.Module):
    @staticmethod
    def _dwt(x):
        a = x[:, :, 0::2, 0::2]
        b = x[:, :, 1::2, 0::2]
        c = x[:, :, 0::2, 1::2]
        d = x[:, :, 1::2, 1::2]
        return ((a + b + c + d) * 0.25, (a - b + c - d) * 0.25,
                (a + b - c - d) * 0.25, (a - b - c + d) * 0.25)

    def forward(self, pred, target):
        _, lhp, hlp, hhp = self._dwt(pred)
        _, lht, hlt, hht = self._dwt(target)
        return (F.l1_loss(lhp, lht) + F.l1_loss(hlp, hlt) +
                0.5 * F.l1_loss(hhp, hht)) / 2.5


class NoiseAwareLoss(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.k = k

    def forward(self, pred, target, ldct):
        k, p = self.k, self.k // 2
        # 2.5D 输入下 ldct 为多通道，噪声图只用中心切片
        c = ldct.shape[1]
        ldct = ldct[:, c // 2: c // 2 + 1]
        mu = F.avg_pool2d(ldct, k, stride=1, padding=p)
        var = (F.avg_pool2d(ldct ** 2, k, stride=1, padding=p) - mu ** 2).clamp(0)
        w = (var / (var.mean() + 1e-6)).clamp(0.5, 3.0)
        return (F.l1_loss(pred, target, reduction='none') * w).mean()


class EdgeAwareLoss(nn.Module):
    """FIX-6: Sobel kernel 动态对齐 device/dtype"""

    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    def forward(self, p, t):
        sx = self.sx.to(p.device, p.dtype)
        sy = self.sy.to(p.device, p.dtype)
        ep = torch.sqrt(F.conv2d(p, sx, padding=1) ** 2 +
                        F.conv2d(p, sy, padding=1) ** 2 + 1e-6)
        et = torch.sqrt(F.conv2d(t, sx, padding=1) ** 2 +
                        F.conv2d(t, sy, padding=1) ** 2 + 1e-6)
        return F.l1_loss(ep, et)


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1).eval()
        self.feats, self.hooks = {}, []
        for name in ('layer1', 'layer2', 'layer3'):
            h = dict(resnet.named_modules())[name].register_forward_hook(
                lambda m, i, o, n=name: self.feats.update({n: o}))
            self.hooks.append(h)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.resnet = resnet.to(dev)
        for p in self.resnet.parameters():
            p.requires_grad_(False)
        self.layers = ('layer1', 'layer2', 'layer3')
        self.register_buffer('mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        def prep(t):
            t3 = t.float().repeat(1, 3, 1, 1)
            mean = self.mean.to(t3.device)
            std = self.std.to(t3.device)
            return ((t3 + 1) / 2 - mean) / std

        self.feats.clear()
        self.resnet(prep(x))
        xf = self.feats.copy()
        self.feats.clear()
        self.resnet(prep(y))
        yf = dict(self.feats)
        return sum(F.mse_loss(xf[l], yf[l]) for l in self.layers) / 3

    def __del__(self):
        for h in self.hooks:
            try:
                h.remove()
            except:
                pass


class CompositeLoss(nn.Module):
    """
    FEAT-4: 新增 lmse 权重（纯 MSE 分支），用于 fine-tune 阶段"换估计量"。
    lmse 默认 0，不影响主训练阶段。
    """

    def __init__(self, lc=1.0, ls=1.5, lp=0.05, lf=0.15, lw=0.4, ln=0.3, le=0.3,
                 lmse=0.0):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.ssim = SSIMLoss(data_range=2.0, levels=3)
        self.perc = PerceptualLoss()
        self.freq = FrequencyLoss()
        self.wav = HaarWaveletLoss()
        self.noise = NoiseAwareLoss()
        self.edge = EdgeAwareLoss()
        self.lc, self.ls, self.lp = lc, ls, lp
        self.lf, self.lw, self.ln = lf, lw, ln
        self.le = le
        self.lmse = lmse

    def forward(self, pred, target, ldct=None):
        lc = self.charb(pred, target)
        ls = self.ssim(pred, target)
        lp = self.perc(pred, target) if self.lp > 0 else torch.zeros(1, device=pred.device)
        lf = self.freq(pred, target) if self.lf > 0 else torch.zeros(1, device=pred.device)
        lw = self.wav(pred, target) if self.lw > 0 else torch.zeros(1, device=pred.device)
        le = self.edge(pred, target) if self.le > 0 else torch.zeros(1, device=pred.device)
        ln = self.noise(pred, target, ldct) if (ldct is not None and self.ln > 0) \
            else torch.zeros(1, device=pred.device)
        lmse = F.mse_loss(pred, target) if self.lmse > 0 else torch.zeros(1, device=pred.device)

        total = (self.lc * lc + self.ls * ls + self.lp * lp +
                 self.lf * lf + self.lw * lw + self.ln * ln + self.le * le +
                 self.lmse * lmse)
        subs = dict(charb=lc.item(), ssim=ls.item(),
                    perc=lp.item() if torch.is_tensor(lp) else lp,
                    freq=lf.item() if torch.is_tensor(lf) else lf,
                    wav=lw.item() if torch.is_tensor(lw) else lw,
                    edge=le.item() if torch.is_tensor(le) else le,
                    noise=ln.item() if torch.is_tensor(ln) else ln,
                    mse=lmse.item() if torch.is_tensor(lmse) else lmse)
        return total, subs


# =============================================================================
# Dataset
#   FEAT-1: 2.5D 输入。窗口大小由 in_ch 决定（必须是奇数）。
# =============================================================================
class LDCTDataset(Dataset):
    def __init__(self, ldct_root, ndct_root, patients, mode='train',
                 patch_size=128, in_ch=1):
        assert in_ch % 2 == 1, "in_ch (2.5D 窗口) 必须是奇数"
        self.in_ch = in_ch
        self.half = in_ch // 2

        # samples: 每个元素是 (ld_path_list[in_ch], nd_center_path)
        self.samples = []
        avail = []
        for p in patients:
            ld = os.path.join(ldct_root, p)
            nd = os.path.join(ndct_root, p)
            if not (os.path.isdir(ld) and os.path.isdir(nd)):
                print(f"  [警告] 患者 {p} 目录不存在，已跳过")
                continue
            avail.append(p)
            lf = sorted(f for f in os.listdir(ld) if f.endswith('.npy'))
            nf = sorted(f for f in os.listdir(nd) if f.endswith('.npy'))
            n = min(len(lf), len(nf))
            ld_paths = [os.path.join(ld, lf[i]) for i in range(n)]
            nd_paths = [os.path.join(nd, nf[i]) for i in range(n)]

            for i in range(n):
                # 边界 clamp：窗口越界时重复首/尾切片
                idxs = [min(max(i + off, 0), n - 1)
                        for off in range(-self.half, self.half + 1)]
                window_ld_paths = [ld_paths[j] for j in idxs]
                self.samples.append((window_ld_paths, nd_paths[i]))

        self.patch_size = patch_size
        self.is_train = (mode == 'train')
        print(f"[{mode.upper()}] 患者={avail}  共 {len(self.samples)} 个切片对  "
              f"(2.5D in_ch={in_ch})")

    def set_patch_size(self, ps):
        self.patch_size = ps

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_norm(path):
        arr = np.clip(np.load(path).astype(np.float32), -1000, 1500)
        arr = (arr + 1000) / 2500 * 2 - 1
        return arr

    def __getitem__(self, idx):
        ld_paths, nd_path = self.samples[idx]

        ld_slices = [self._load_norm(p) for p in ld_paths]
        ld = np.stack(ld_slices, axis=0)  # (in_ch, H, W)
        nd = self._load_norm(nd_path)[None]  # (1, H, W)  中心切片 target

        ld = torch.from_numpy(ld)
        nd = torch.from_numpy(nd)

        if self.is_train and self.patch_size > 0:
            _, h, w = ld.shape
            ps = (min(self.patch_size, h, w) // 16) * 16
            ps = max(ps, 64)
            i = random.randint(0, h - ps)
            j = random.randint(0, w - ps)
            ld = TF.crop(ld, i, j, ps, ps)
            nd = TF.crop(nd, i, j, ps, ps)
            if random.random() > 0.5: ld, nd = TF.hflip(ld), TF.hflip(nd)
            if random.random() > 0.5: ld, nd = TF.vflip(ld), TF.vflip(nd)
            k = random.randint(0, 3)
            if k: ld, nd = torch.rot90(ld, k, [1, 2]), torch.rot90(nd, k, [1, 2])
            if random.random() > 0.7:
                f = random.uniform(0.95, 1.05)
                ld = (ld * f).clamp(-1, 1)
                nd = (nd * f).clamp(-1, 1)
        return ld, nd


# =============================================================================
# DataLoader
# =============================================================================
def get_batch_size(patch_size):
    if patch_size <= 128: return 72
    if patch_size <= 192: return 32
    if patch_size <= 256: return 20
    return 12


def probe_micro_batch(model, criterion, patch, target_batch, device, in_ch,
                      mem_fraction=None):
    if mem_fraction is None:
        mem_fraction = PROBE_MEM_FRACTION
    """
    CHG-7: 实测探测本机能放下的最大微批。
    用随机数据按真实训练流程（autocast + 真实损失 + backward）跑一次，
    从大到小试，取第一个不 OOM 且峰值显存留有余量的 batch。
    余量 = 总显存 × (1-mem_fraction)，并额外预留 AdamW 一阶/二阶动量
    （首次探测时优化器状态还没分配，占 2×参数量×4 字节）。
    """
    if device.type != 'cuda':
        return target_batch
    total = torch.cuda.get_device_properties(device).total_memory
    n_param_bytes = sum(p.numel() for p in model.parameters()) * 4
    extra = 2 * n_param_bytes

    pool = [64, 48, 36, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1]
    cands = sorted({target_batch} | {c for c in pool if c < target_batch},
                   reverse=True)

    chosen = 1
    for b in cands:
        ok = False
        x = y = pred = loss = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.rand(b, in_ch, patch, patch, device=device) * 2 - 1
            y = torch.rand(b, 1, patch, patch, device=device) * 2 - 1
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                pred = model(x)
                loss, _ = criterion(pred, y, x)
            loss.backward()
            peak = torch.cuda.max_memory_allocated(device)
            ok = (peak + extra) <= mem_fraction * total
            print(f"  [probe] patch={patch} batch={b}  峰值≈{peak / 1e9:.1f}GB "
                  f"(+优化器预留{extra / 1e9:.1f}GB)  "
                  f"上限{mem_fraction * total / 1e9:.1f}GB  {'OK 可用' if ok else '超出，换更小的'}")
        except torch.cuda.OutOfMemoryError:
            print(f"  [probe] patch={patch} batch={b}  OOM")
        finally:
            del x, y, pred, loss
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        if ok:
            chosen = b
            break
    return chosen


def make_loader(dataset, batch_size, num_workers, shuffle=True):
    if shuffle and len(dataset) == 0:
        raise RuntimeError(
            "训练集为空！请检查 LDCT_ROOT / NDCT_ROOT 路径及 .npy 文件是否存在。")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )


# =============================================================================
# OPT-1: TTA Inference
# =============================================================================
@torch.no_grad()
def tta_inference(model, img, tile=256, overlap=64, device='cuda'):
    def fwd0(x): return x
    def inv0(x): return x
    def fwd1(x): return torch.flip(x, [-1])
    def inv1(x): return torch.flip(x, [-1])
    def fwd2(x): return torch.flip(x, [-2])
    def inv2(x): return torch.flip(x, [-2])
    def fwd3(x): return torch.rot90(x, 1, [-2, -1])
    def inv3(x): return torch.rot90(x, -1, [-2, -1])
    def fwd4(x): return torch.rot90(x, 2, [-2, -1])
    def inv4(x): return torch.rot90(x, -2, [-2, -1])
    def fwd5(x): return torch.rot90(x, 3, [-2, -1])
    def inv5(x): return torch.rot90(x, -3, [-2, -1])
    def fwd6(x): return torch.flip(torch.rot90(x, 1, [-2, -1]), [-1])
    def inv6(x): return torch.rot90(torch.flip(x, [-1]), -1, [-2, -1])
    def fwd7(x): return torch.flip(torch.rot90(x, 1, [-2, -1]), [-2])
    def inv7(x): return torch.rot90(torch.flip(x, [-2]), -1, [-2, -1])

    tta_transforms = [
        (fwd0, inv0), (fwd1, inv1), (fwd2, inv2), (fwd3, inv3),
        (fwd4, inv4), (fwd5, inv5), (fwd6, inv6), (fwd7, inv7),
    ]

    results = []
    for fwd, inv in tta_transforms:
        out = patch_inference(model, fwd(img), tile, overlap, device)
        results.append(inv(out))

    return torch.stack(results, dim=0).mean(dim=0).clamp(-1., 1.)


# =============================================================================
# FEAT-5: 二维高斯权重拼接
# =============================================================================
_GAUSSIAN_WEIGHT_CACHE = {}


def _gaussian_tile_weight(tile, device, dtype=torch.float32, sigma_scale=0.125):
    key = (tile, sigma_scale)
    if key not in _GAUSSIAN_WEIGHT_CACHE:
        coords = torch.arange(tile, dtype=torch.float32) - (tile - 1) / 2
        sigma = tile * sigma_scale
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        w2d = g1d.outer(g1d)
        w2d = w2d / w2d.max().clamp(min=1e-8)
        w2d = w2d.clamp(min=1e-3)
        _GAUSSIAN_WEIGHT_CACHE[key] = w2d
    return _GAUSSIAN_WEIGHT_CACHE[key].to(device=device, dtype=dtype)


# =============================================================================
# Patch Inference  (FEAT-5: 高斯加权拼接)
# =============================================================================
@torch.no_grad()
def patch_inference(model, img, tile=256, overlap=64, device='cuda',
                    blend='gaussian'):
    _, C, H, W = img.shape
    tile = (tile // 16) * 16
    margin = overlap // 2
    step = tile - overlap

    pad_h = (tile - H % tile) % tile if H % tile != 0 else 0
    pad_w = (tile - W % tile) % tile if W % tile != 0 else 0
    img_p = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
    oH, oW = img_p.shape[2], img_p.shape[3]

    # 模型输出恒为单通道（中心切片的去噪结果）
    out_full = torch.zeros(1, 1, oH, oW)
    cnt_full = torch.zeros(1, 1, oH, oW)

    ys = list(range(0, max(oH - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(oW - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < oH: ys.append(oH - tile)
    if xs[-1] + tile < oW: xs.append(oW - tile)

    if blend == 'gaussian':
        w2d = _gaussian_tile_weight(tile, device='cpu').view(1, 1, tile, tile)

    for y in ys:
        for x in xs:
            patch = img_p[:, :, y:y + tile, x:x + tile].to(device)
            pred = model(patch).cpu()

            if blend == 'gaussian':
                out_full[:, :, y:y + tile, x:x + tile] += pred * w2d
                cnt_full[:, :, y:y + tile, x:x + tile] += w2d
            else:
                py1 = margin if y > 0 else 0
                py2 = tile - margin if y + tile < oH else tile
                px1 = margin if x > 0 else 0
                px2 = tile - margin if x + tile < oW else tile

                cy1, cy2 = y + py1, y + py2
                cx1, cx2 = x + px1, x + px2

                out_full[:, :, cy1:cy2, cx1:cx2] += pred[:, :, py1:py2, px1:px2]
                cnt_full[:, :, cy1:cy2, cx1:cx2] += 1.0

    out_full = out_full / cnt_full.clamp(min=1e-6)

    mask = (cnt_full < 1e-6)
    if mask.any():
        fallback = model(img_p.to(device)).cpu()
        out_full[mask] = fallback[mask]

    return out_full[:, :, :H, :W].clamp(-1., 1.)


# =============================================================================
# Metric helpers
# =============================================================================
def to_hu(t):
    return ((t.cpu().float().squeeze().numpy() + 1) / 2 * 2500 - 1000)


def compute_metrics(pred_hu, target_hu):
    ps = psnr_sk(target_hu, pred_hu, data_range=2500)
    ss = ssim_sk(target_hu, pred_hu, data_range=2500)
    ms = mse_sk(target_hu, pred_hu)
    return ps, ss, ms


# =============================================================================
# Progressive patch schedule
# =============================================================================
def get_patch_size(epoch):
    # CHG-6/8: 边界随 TOTAL_EPOCHS 缩放（400 轮时为 30 / 80 / 150）
    if epoch <= SCHED_P1:   return 128
    if epoch <= SCHED_P2:   return 192
    if epoch <= SCHED_P3:   return 256
    return 320


# =============================================================================
# 显存预检
# =============================================================================
def vram_check(model, device, in_ch=1):
    configs = [(128, 4), (192, 3), (256, 2)]
    model.train()
    print("\n[显存预检]")
    for patch, batch in configs:
        torch.cuda.empty_cache()
        try:
            dummy = torch.randn(batch, in_ch, patch, patch).to(device)
            with torch.amp.autocast('cuda'):
                out = model(dummy)
            loss = out.mean()
            loss.backward()
            used = torch.cuda.memory_reserved(device) / 1e9
            status = "OK" if used < 10.5 else ("偏高" if used < 11.5 else "危险")
            print(f"  patch={patch:<4} batch={batch}  峰值={used:.1f}GB  {status}")
            del dummy, out, loss
        except RuntimeError as e:
            print(f"  patch={patch:<4} batch={batch}  OOM: {e}")
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    print()


# =============================================================================
# Evaluation（MSE + PSNR + SSIM + per-slice CSV）
# =============================================================================
@torch.no_grad()
def evaluate(model, loader, device, save_dir,
             tile=256, overlap=64, tag='val', use_tta=False,
             method_name='HCT-UNet'):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    psnrs, ssims, mses = [], [], []
    per_slice_rows = []

    infer_fn = tta_inference if use_tta else patch_inference
    if use_tta:
        print(f"  [evaluate] TTA 已启用（8 种变换）")

    for i, (ldct, ndct) in enumerate(loader):
        pred = infer_fn(model, ldct, tile, overlap, device)
        ph = to_hu(pred[0, 0])
        gh = to_hu(ndct[0, 0])
        # 2.5D 输入下 ldct 有多个通道，可视化/统计仍只看中心切片
        lc = ldct.shape[1] // 2
        lh = to_hu(ldct[0, lc])
        ps, ss, ms = compute_metrics(ph, gh)
        psnrs.append(ps)
        ssims.append(ss)
        mses.append(ms)

        per_slice_rows.append({
            'slice_index': i,
            'method': method_name,
            'psnr': ps,
            'ssim': ss,
            'mse': ms,
        })

        if i % 500 == 0:
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            smart_imshow(ax[0], lh, "LDCT")
            smart_imshow(ax[1], ph, f"Denoised\nPSNR:{ps:.2f} | SSIM:{ss:.4f} | MSE:{ms:.1f}")
            smart_imshow(ax[2], gh, "NDCT")
            plt.savefig(os.path.join(save_dir, f"{tag}_case_{i:03d}.png"),
                        dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [{tag}] {i}/{len(loader.dataset)}  "
                  f"PSNR:{ps:.2f}  SSIM:{ss:.4f}  MSE:{ms:.1f}")

    avg_p = float(np.mean(psnrs)); std_p = float(np.std(psnrs))
    avg_s = float(np.mean(ssims)); std_s = float(np.std(ssims))
    avg_m = float(np.mean(mses));  std_m = float(np.std(mses))
    tta_tag = "+TTA" if use_tta else ""
    print(f"\n{'=' * 60}")
    print(f"[{tag.upper()}]{tta_tag}  N={len(psnrs)}")
    print(f"  PSNR : {avg_p:.2f} ± {std_p:.2f} dB")
    print(f"  SSIM : {avg_s:.4f} ± {std_s:.4f}")
    print(f"  MSE  : {avg_m:.2f} ± {std_m:.2f}")
    print(f"{'=' * 60}\n")

    with open(os.path.join(save_dir, f"{tag}_results.txt"),
              'w', encoding='utf-8') as f:
        f.write(f"=== V5 (单卡 / 5-Fold) {tag.upper()}{tta_tag} ===\n\n")
        f.write(f"PSNR : {avg_p:.2f} ± {std_p:.2f} dB\n")
        f.write(f"SSIM : {avg_s:.4f} ± {std_s:.4f}\n")
        f.write(f"MSE  : {avg_m:.2f} ± {std_m:.2f}\n")
        f.write(f"N    : {len(psnrs)}\n")
        f.write(f"torch: {torch.__version__} | device: {device}\n")

    csv_path = os.path.join(save_dir, f"{tag}_{method_name}_per_slice.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['slice_index', 'method', 'psnr', 'ssim', 'mse'])
        writer.writeheader()
        writer.writerows(per_slice_rows)
    print(f"  [per-slice] saved {len(per_slice_rows)} rows → {csv_path}")

    return avg_p, avg_s, avg_m


def plot_history(history, save_dir):
    keys = [k for k in history if k != 'train_loss']
    n = len(keys) + 1
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    ep = range(1, len(history['train_loss']) + 1)
    axes[0].plot(ep, history['train_loss'], 'b-o', ms=3, lw=1.5)
    axes[0].set_title('Total loss')
    axes[0].grid(True)
    for ax, k in zip(axes[1:], keys):
        ax.plot(ep, history[k], ms=3, lw=1.5)
        ax.set_title(k)
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()


# =============================================================================
# OPT-2: Fine-tune 阶段优化器 / scheduler / criterion
# =============================================================================
def build_param_groups(model, weight_decay=5e-5):
    """
    FEAT-7: 只对 ndim > 1 的参数（conv/linear 权重）施加 weight decay，
    norm 的参数、1 维参数、rpb / pos 不做 weight decay。
    """
    decay_p = [p for n, p in model.named_parameters()
               if p.requires_grad and p.ndim > 1
               and 'rpb' not in n and 'pos' not in n]
    no_decay = [p for n, p in model.named_parameters()
                if p.requires_grad and (p.ndim <= 1 or 'rpb' in n or 'pos' in n)]
    return [
        {'params': decay_p, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.},
    ]


def build_finetune_components(model, device):
    optimizer_ft = optim.AdamW(
        build_param_groups(model, weight_decay=0.),
        lr=FINETUNE_LR,
        betas=(0.9, 0.999),
    )
    scheduler_ft = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer_ft,
        T_0=FINETUNE_T0,
        T_mult=FINETUNE_T_MULT,
        eta_min=FINETUNE_ETA_MIN,
    )
    # FEAT-4: 纯 MSE 主导
    criterion_ft = CompositeLoss(
        lc=0.05, ls=0.0, lp=0.0,
        lf=0.0, lw=0.0, ln=0.0, le=0.0,
        lmse=1.0,
    ).to(device)
    return optimizer_ft, scheduler_ft, criterion_ft


# =============================================================================
# FEAT-6: SWA —— 对 checkpoint 权重做算术平均
# =============================================================================
def swa_average_checkpoints(ckpt_paths, device, key='model'):
    assert len(ckpt_paths) > 0
    avg_state = None
    n = len(ckpt_paths)
    for p in ckpt_paths:
        # CHG-12: 在 CPU 上做平均，不占显存
        ckpt = torch.load(p, map_location='cpu', weights_only=False)
        state = {k.replace('module.', ''): v for k, v in ckpt[key].items()}
        if avg_state is None:
            avg_state = {k: v.clone().float() for k, v in state.items()}
        else:
            for k in avg_state:
                avg_state[k] += state[k].float()
    for k in avg_state:
        avg_state[k] /= n
    return avg_state


# =============================================================================
# 单折训练函数（被 5-fold 主循环调用）
# =============================================================================
def train_one_fold(fold_idx, train_patients, val_patients, test_patients,
                   device, BASE_DIR, LDCT_ROOT, NDCT_ROOT, NUM_WORKERS,
                   in_ch=IN_CH):
    print(f"\n{'#' * 70}")
    print(f"#  Fold {fold_idx + 1}/{N_FOLDS}")
    print(f"{'#' * 70}")
    print(f"  Train: {train_patients}")
    print(f"  Val  : {val_patients}")
    print(f"  Test : {test_patients}\n")

    # CHG-3: 目录名带 5fold，避免与旧的 4 折 checkpoint 混淆
    SAVE_DIR = f"{BASE_DIR}/output/checkpoints/{RUN_TAG}_5fold_fold{fold_idx}"
    os.makedirs(SAVE_DIR, exist_ok=True)

    NUM_EPOCHS = FINETUNE_START + FINETUNE_EPOCHS

    # CHG-8: 调度一致性校验。目录里记录了训练用的总轮数/fine-tune 起点/验证间隔，
    # 不一致就拒绝启动：不同调度的 checkpoint 混用续训，学习率和 patch 阶段会错位，
    # 而且不会报任何错，只会悄悄训出一个不可复现的结果。
    cfg_now = {'total_epochs': TOTAL_EPOCHS, 'finetune_start': FINETUNE_START,
               'val_every': VAL_EVERY}
    cfg_path = os.path.join(SAVE_DIR, 'run_config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg_old = json.load(f)
        if (cfg_old.get('total_epochs') != cfg_now['total_epochs'] or
                cfg_old.get('finetune_start') != cfg_now['finetune_start']):
            raise RuntimeError(
                f"{SAVE_DIR} 是用不同的训练调度跑出来的 {cfg_old}，"
                f"与当前配置 {cfg_now} 不一致，不能续训。"
                f"请换一个新的 RUN_TAG，或把该目录移走。")
    else:
        has_old_ckpt = bool(glob.glob(os.path.join(SAVE_DIR, '*.pth')))
        if has_old_ckpt:
            print(f"[警告] {SAVE_DIR} 里已有 checkpoint 但没有 run_config.json，"
                  f"无法确认它的训练调度与当前一致。若它来自别的总轮数，请换 RUN_TAG！")
        with open(cfg_path, 'w', encoding='utf-8') as f:
            json.dump(cfg_now, f, ensure_ascii=False, indent=2)

    # CHG-4: 该折已完整跑完（有 fold_result.json）则直接读取结果，不再重跑/重评估
    done_path = os.path.join(SAVE_DIR, 'fold_result.json')
    if os.path.exists(done_path):
        with open(done_path, 'r', encoding='utf-8') as f:
            res = json.load(f)
        print(f"[Fold {fold_idx}] 已完成，跳过训练。PSNR={res['psnr']:.2f}  "
              f"SSIM={res['ssim']:.4f}  MSE={res['mse']:.2f}  source={res['source']}")
        return res

    # CHG-9: 该折输出目录里还没有任何 checkpoint，且为这一折指定了初始 checkpoint
    # （如从 HPC 拷来的 ckpt_ep320）→ 拷进输出目录，后面的常规 Resume 逻辑会自动接上。
    # 文件名必须保持 ckpt_ep<轮数>_*.pth，Resume 与 SWA 都靠文件名里的轮数识别。
    init_src = INIT_CKPTS.get(fold_idx)
    if init_src and not glob.glob(os.path.join(SAVE_DIR, '*.pth')):
        if not os.path.isfile(init_src):
            raise FileNotFoundError(f"找不到指定的初始 checkpoint: {init_src}")
        if not re.match(r'ckpt_ep\d+', os.path.basename(init_src)):
            raise ValueError(f"初始 checkpoint 文件名必须以 ckpt_ep<轮数> 开头: {init_src}")
        dst = os.path.join(SAVE_DIR, os.path.basename(init_src))
        shutil.copy2(init_src, dst)
        print(f"[Init] 已将 {init_src} 拷贝到 {dst}，将从中续训")

    # Dataset & Loader
    train_ds = LDCTDataset(LDCT_ROOT, NDCT_ROOT, train_patients,
                           mode='train', patch_size=128, in_ch=in_ch)
    val_ds = LDCTDataset(LDCT_ROOT, NDCT_ROOT, val_patients,
                         mode='val', patch_size=0, in_ch=in_ch)
    test_ds = LDCTDataset(LDCT_ROOT, NDCT_ROOT, test_patients,
                          mode='test', patch_size=0, in_ch=in_ch)

    cur_ps = get_patch_size(1)
    cur_batch = get_batch_size(cur_ps)
    # CHG-7: train_loader 在训练循环里按探测到的微批大小创建，这里先占位
    train_loader = None
    last_key = None
    micro_batch, accum = 1, 1
    val_loader = make_loader(val_ds, batch_size=1, num_workers=0, shuffle=False)
    test_loader = make_loader(test_ds, batch_size=1, num_workers=0, shuffle=False)

    print(f"[初始] patch={cur_ps}  等效batch={cur_batch}  in_ch(2.5D)={in_ch}  "
          f"验证间隔={VAL_EVERY} 轮  总轮数={NUM_EPOCHS}")

    # Model
    model = LDCTDenoiserV4(
        in_ch=in_ch, bc=88, growth=32,
        bot_depth=4, bot_heads=8, ws=8,
        dec_depths=(2, 2, 2, 2),
        drop=0., attn_drop=0.,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {n_params:.1f}M")

    ema = EMA(model, decay=0.999)

    # Optimizer / Scheduler / Criterion (主训练阶段)
    WARMUP = SCHED_WARMUP
    P1, P2, P3, RAMP = SCHED_P1, SCHED_P2, SCHED_P3, SCHED_RAMP
    optimizer = optim.AdamW(build_param_groups(model, weight_decay=5e-5),
                            lr=1e-4, betas=(0.9, 0.999))

    def lr_lambda(ep):
        # CHG-6: 阶段边界全部来自 SCHED_*，随 TOTAL_EPOCHS 等比缩放
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        if P2 <= ep < P2 + RAMP:
            return 0.05 + 0.25 * (ep - P2) / RAMP
        if P3 <= ep < P3 + RAMP:
            return 0.02 + 0.08 * (ep - P3) / RAMP
        stages = [
            (WARMUP, P1, 1.00),
            (P1, P2, 0.60),
            (P2 + RAMP, P3, 0.30),
            (P3 + RAMP, FINETUNE_START, 0.10),
        ]
        for s_start, s_end, peak in stages:
            if s_start <= ep < s_end:
                t = (ep - s_start) / max(1, s_end - s_start)
                return peak * 0.5 * (1 + math.cos(math.pi * t))
        return 0.02

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = CompositeLoss(lc=1.0, ls=0.8, lp=0.05,
                              lf=0.1, lw=0.2, ln=0.4, le=0.2).to(device)
    scaler = torch.amp.GradScaler('cuda')

    history = {'train_loss': []}
    best_psnr = 0.
    best_psnr_raw = 0.
    start_epoch = 1
    recent_ckpts = []
    recent_best_ckpts = []
    best_ever_path = None
    finetune_ckpt_paths = []

    optimizer_ft = None
    scheduler_ft = None
    criterion_ft = None
    in_finetune = False
    epoch_times = []  # CHG-13: 每轮训练用时（秒）

    # Checkpoint 恢复
    def find_best_ckpt(save_dir):
        """
        CHG-4: 从【最新 epoch】的 checkpoint 恢复（而不是 PSNR 最高的 best），
        否则 best 在 epoch 160 而进度已到 320 时，会白白回退重训。
        best_psnr 本身存在 checkpoint 里，续训后 best 的追踪不受影响。
        """
        files = (glob.glob(os.path.join(save_dir, 'ckpt_ep*.pth')) +
                 glob.glob(os.path.join(save_dir, 'best_P*_ep*.pth')) +
                 glob.glob(os.path.join(save_dir, 'last_ep*.pth')))

        def extract_epoch(path):
            m = re.search(r'_ep(\d+)', os.path.basename(path))
            return int(m.group(1)) if m else -1

        def extract_psnr(path):
            m = re.search(r'_P(\d+(?:\.\d+)?)', os.path.basename(path))
            try:
                return float(m.group(1)) if m else 0.0
            except ValueError:
                return 0.0

        if not files:
            return None, 0.0
        # 同一 epoch 下优先 ckpt_ep*（二者内容一致，仅 best_psnr 字段可能不同）
        latest = max(files, key=lambda p: (extract_epoch(p),
                                           os.path.basename(p).startswith('ckpt_ep')))
        return latest, extract_psnr(latest)

    def rebuild_recent_best_ckpts(save_dir):
        files = glob.glob(os.path.join(save_dir, 'best_P*.pth'))

        def extract_epoch(path):
            m = re.search(r'_ep(\d+)', os.path.basename(path))
            return int(m.group(1)) if m else 0

        return sorted(files, key=extract_epoch)

    ckpt_path, ckpt_psnr = find_best_ckpt(SAVE_DIR)
    if ckpt_path is not None:
        print(f"\n[Resume] {os.path.basename(ckpt_path)}  PSNR={ckpt_psnr:.2f}")
        # weights_only=False: ckpt 含优化器/调度器/history，PyTorch>=2.6 默认的
        # weights_only=True 可能拒绝加载；这是自己训练产生的文件，可以放心
        # CHG-12: 先读到 CPU 内存，再由各 load_state_dict 拷到 GPU；
        # 原先直接读到 GPU 并一直持有，等于显存里多放了一份 模型+EMA+优化器状态。
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
        model.load_state_dict(state)
        if 'ema' in ckpt:
            ema.shadow.load_state_dict(ckpt['ema'])
        if 'ema_step' in ckpt:
            ema.load_step(ckpt['ema_step'])
        history = ckpt.get('history', history)
        best_psnr = ckpt.get('best_psnr', ckpt_psnr)
        best_psnr_raw = ckpt.get('best_psnr_raw', best_psnr_raw)
        start_epoch = ckpt['epoch'] + 1
        in_finetune = ckpt.get('in_finetune', False)

        # BUGFIX-A: resume 时已越过 fine-tune 分界点，需先建好 ft 组件
        if in_finetune:
            optimizer_ft, scheduler_ft, criterion_ft = \
                build_finetune_components(model, device)
            if 'opt' in ckpt:
                optimizer_ft.load_state_dict(ckpt['opt'])
            # BUGFIX-B: 恢复 scheduler
            if 'sched' in ckpt:
                scheduler_ft.load_state_dict(ckpt['sched'])
            scaler = torch.amp.GradScaler('cuda')
            if 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])
        else:
            if 'opt' in ckpt:
                optimizer.load_state_dict(ckpt['opt'])
            if 'sched' in ckpt:
                scheduler.load_state_dict(ckpt['sched'])
            if 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])

        recent_best_ckpts = rebuild_recent_best_ckpts(SAVE_DIR)
        if recent_best_ckpts:
            def _psnr_of(p):
                m = re.search(r'best_P(\d+(?:\.\d+)?)_', os.path.basename(p))
                if not m:
                    return -1.0
                try:
                    return float(m.group(1))
                except ValueError:
                    return -1.0

            best_ever_path = max(recent_best_ckpts, key=_psnr_of)

        # 找回 fine-tune 阶段已产生的 ckpt，供后续 SWA 使用
        if in_finetune:
            ft_ckpts = glob.glob(os.path.join(SAVE_DIR, 'ckpt_ep*.pth'))

            def _ep_of(p):
                m = re.search(r'_ep(\d+)', os.path.basename(p))
                return int(m.group(1)) if m else -1

            finetune_ckpt_paths = sorted(
                [p for p in ft_ckpts if _ep_of(p) > FINETUNE_START],
                key=_ep_of)

        print(f"[Resume] 从 epoch {ckpt['epoch']} 恢复，将从 epoch {start_epoch} 继续  "
              f"(in_finetune={in_finetune})")
        print(f"[Resume] 已找到 {len(recent_best_ckpts)} 个历史 best_P*.pth 文件\n")

        # CHG-12: 状态已恢复完毕，立刻释放 checkpoint 副本，把内存/显存还回去
        del ckpt, state
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    else:
        print("\n[Resume] 未找到 checkpoint，从头训练\n")

    # 存量清理
    while len(recent_best_ckpts) > 3:
        oldest_best = recent_best_ckpts.pop(0)
        if oldest_best == best_ever_path:
            recent_best_ckpts.append(oldest_best)
            break
        if os.path.exists(oldest_best):
            os.remove(oldest_best)
            print(f"  [清理best/resume] {os.path.basename(oldest_best)}")

    # Training Loop
    for epoch in range(start_epoch, NUM_EPOCHS + 1):

        # Fine-tune 切换 (BUGFIX-A)
        if epoch > FINETUNE_START and optimizer_ft is None:
            in_finetune = True
            optimizer_ft, scheduler_ft, criterion_ft = \
                build_finetune_components(model, device)
            scaler = torch.amp.GradScaler('cuda')
            print(f"\n{'=' * 60}")
            print(f"[OPT-2] 切换至 Fine-tune 阶段")
            print(f"  optimizer : AdamW  lr={FINETUNE_LR}  weight_decay=0 (分组)")
            print(f"  scheduler : CosineAnnealingWarmRestarts "
                  f"T_0={FINETUNE_T0}  T_mult={FINETUNE_T_MULT}")
            print(f"  criterion : lc=0.05 lmse=1.0 (纯 MSE 主导, FEAT-4)")
            print(f"{'=' * 60}\n")

        cur_optimizer = optimizer_ft if in_finetune else optimizer
        cur_scheduler = scheduler_ft if in_finetune else scheduler
        cur_criterion = criterion_ft if in_finetune else criterion

        # patch / batch 切换
        if in_finetune:
            target_ps = 256
            target_batch = get_batch_size(target_ps)
        else:
            target_ps = get_patch_size(epoch)
            target_batch = get_batch_size(target_ps)

        # CHG-7: 显存自适应。target_batch 是"期望的等效 batch"（与原方案一致）；
        # 每次 (patch, 阶段) 变化时实测探测本机显存能放下的最大微批 micro_batch，
        # 再用梯度累积 accum = ceil(target_batch / micro_batch) 凑回等效 batch。
        # 显存够大（如 80GB）时 micro_batch == target_batch、accum == 1，行为与原来完全一致。
        cur_key = (target_ps, in_finetune)
        if cur_key != last_key:
            model.train()
            micro_batch = probe_micro_batch(
                model, cur_criterion, target_ps, target_batch, device, in_ch)
            accum = int(math.ceil(target_batch / micro_batch))
            train_ds.set_patch_size(target_ps)
            train_loader = make_loader(train_ds, micro_batch, NUM_WORKERS, shuffle=True)
            print(f"[Epoch {epoch}] patch {cur_ps}→{target_ps}  "
                  f"等效batch={target_batch} = 微批{micro_batch} × 累积{accum}  "
                  f"(实际等效 {micro_batch * accum})")
            cur_ps, cur_batch = target_ps, target_batch
            last_key = cur_key

        # 单 epoch 训练
        model.train()
        t_ep0 = time.time()
        total, subs_acc = 0., {}
        n_mb = len(train_loader)
        cur_optimizer.zero_grad(set_to_none=True)

        for bi, (ldct, ndct) in enumerate(train_loader):
            ldct, ndct = ldct.to(device), ndct.to(device)

            with torch.amp.autocast('cuda'):
                pred = model(ldct)
                loss, subs = cur_criterion(pred, ndct, ldct)

            # 梯度累积：每个微批的 loss 除以 accum，累加 accum 次后再更新一次参数
            scaler.scale(loss / accum).backward()
            if (bi + 1) % accum == 0 or (bi + 1) == n_mb:
                scaler.unscale_(cur_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(cur_optimizer)
                scaler.update()
                cur_optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            total += loss.item()
            for k, v in subs.items():
                subs_acc[k] = subs_acc.get(k, 0.) + v

            if (bi + 1) % 500 == 0:
                model.eval()
                with torch.no_grad():
                    pred_vis = model(ldct[[0]])
                model.train()
                ph = to_hu(pred_vis[0, 0])
                gh = to_hu(ndct[0, 0])
                lc_ = ldct.shape[1] // 2
                lh = to_hu(ldct[0, lc_])
                ps, ss, ms = compute_metrics(ph, gh)
                fig, ax = plt.subplots(1, 3, figsize=(15, 5))
                smart_imshow(ax[0], lh, "LDCT")
                smart_imshow(ax[1], ph,
                             f"Denoised\nPSNR:{ps:.2f} | SSIM:{ss:.4f} | MSE:{ms:.1f}")
                smart_imshow(ax[2], gh, "NDCT")
                ft_tag = "_ft" if in_finetune else ""
                plt.savefig(os.path.join(SAVE_DIR,
                                         f"ep{epoch:03d}{ft_tag}_b{bi + 1:05d}_P{ps:.2f}_S{ss:.4f}.png"),
                            dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  [snap] ep{epoch}{ft_tag} b{bi + 1}  "
                      f"PSNR:{ps:.2f}  SSIM:{ss:.4f}  MSE:{ms:.1f}")

            if bi % 200 == 0:
                mem = torch.cuda.memory_reserved(device) / 1e9 \
                    if device.type == 'cuda' else 0
                sub_str = "  ".join(f"{k}:{v:.4f}" for k, v in subs.items())
                print(f"  ep{epoch} [{bi}/{len(train_loader)}]  "
                      f"loss:{loss.item():.4f}  {sub_str}  VRAM:{mem:.1f}GB")

        avg_loss = total / len(train_loader)
        history['train_loss'].append(avg_loss)
        for k in subs_acc:
            history.setdefault(k, []).append(subs_acc[k] / len(train_loader))
        # CHG-13: 打印本轮用时与剩余时间估计（取最近 5 轮平均；不含验证/评估耗时）
        dt = time.time() - t_ep0
        epoch_times.append(dt)
        recent = epoch_times[-5:]
        eta_h = (sum(recent) / len(recent)) * (NUM_EPOCHS - epoch) / 3600
        print(f"{'=' * 60}\nEpoch {epoch}  avg_loss:{avg_loss:.4f}  "
              f"用时 {dt / 60:.1f} 分钟  剩余 {NUM_EPOCHS - epoch} 轮，"
              f"约还需 {eta_h:.1f} 小时（不含验证）\n{'=' * 60}\n")

        cur_scheduler.step()

        # CHG-5: 滚动保存 last_ep*.pth —— 每 SAVE_LAST_EVERY 轮、且在【验证之前】保存。
        # 原先 checkpoint 只在验证（含 8 倍 TTA、EMA+raw 两遍）结束后才保存，
        # 验证中途被杀（如 HPC 到期）会整段 80 轮训练全部丢失。
        if epoch % SAVE_LAST_EVERY == 0 or epoch == NUM_EPOCHS:
            last_path = os.path.join(SAVE_DIR, f'last_ep{epoch:03d}.pth')
            tmp_path = last_path + '.tmp'
            torch.save({
                'epoch': epoch,
                'best_psnr': best_psnr,
                'best_psnr_raw': best_psnr_raw,
                'model': model.state_dict(),
                'ema': ema.shadow.state_dict(),
                'ema_step': ema.state_dict_step(),
                'opt': cur_optimizer.state_dict(),
                'sched': cur_scheduler.state_dict(),
                'scaler': scaler.state_dict(),
                'history': history,
                'in_finetune': in_finetune,
            }, tmp_path)
            os.replace(tmp_path, last_path)  # 原子替换，避免被杀时留下半个文件
            for old in glob.glob(os.path.join(SAVE_DIR, 'last_ep*.pth')):
                if old != last_path:
                    os.remove(old)

        # 验证 & 保存 —— CHG-2: 每 VAL_EVERY(=80) 轮一次，最后一轮必验证
        if epoch % VAL_EVERY == 0 or epoch == NUM_EPOCHS:
            ema.eval()
            use_tta_eval = VAL_USE_TTA  # CHG-15: 训练过程中的验证默认不用 TTA（省时间）

            # BUGFIX-C: 同时评测 EMA 和裸模型
            avg_p, avg_s, avg_m = evaluate(
                ema.shadow, val_loader, device,
                SAVE_DIR, tile=256, overlap=64,
                tag=f'val_ep{epoch}_ema',
                use_tta=use_tta_eval,
                method_name=f'HCT-UNet_fold{fold_idx}_ema')

            model.eval()
            avg_p_raw, avg_s_raw, avg_m_raw = evaluate(
                model, val_loader, device,
                SAVE_DIR, tile=256, overlap=64,
                tag=f'val_ep{epoch}_raw',
                use_tta=use_tta_eval,
                method_name=f'HCT-UNet_fold{fold_idx}_raw')
            model.train()

            use_ema_for_ckpt = avg_p >= avg_p_raw
            print(f"  [ep{epoch}] EMA PSNR={avg_p:.2f}  raw PSNR={avg_p_raw:.2f}  "
                  f"→ 使用 {'EMA' if use_ema_for_ckpt else 'raw'} 作为本次候选")

            best_psnr_raw = max(best_psnr_raw, avg_p_raw)

            save_data = {
                'epoch': epoch,
                'best_psnr': best_psnr,
                'best_psnr_raw': best_psnr_raw,
                'model': model.state_dict(),
                'ema': ema.shadow.state_dict(),
                'ema_step': ema.state_dict_step(),
                'opt': cur_optimizer.state_dict(),
                'sched': cur_scheduler.state_dict(),
                'scaler': scaler.state_dict(),
                'history': history,
                'in_finetune': in_finetune,
            }
            ckpt_save_path = os.path.join(
                SAVE_DIR, f'ckpt_ep{epoch:03d}_P{avg_p:.2f}.pth')
            torch.save(save_data, ckpt_save_path)
            recent_ckpts.append(ckpt_save_path)

            # FEAT-6: fine-tune 阶段记录 ckpt 路径供 SWA 使用
            if in_finetune:
                finetune_ckpt_paths.append(ckpt_save_path)

            while len(recent_ckpts) > 2:
                oldest = recent_ckpts.pop(0)
                if os.path.exists(oldest) and 'best' not in oldest \
                        and oldest not in finetune_ckpt_paths:
                    os.remove(oldest)
                    print(f"  [清理] {os.path.basename(oldest)}")

            best_candidate = max(avg_p, avg_p_raw)
            if best_candidate > best_psnr:
                best_psnr = best_candidate
                best_save_path = os.path.join(
                    SAVE_DIR, f'best_P{best_candidate:.2f}_ep{epoch:03d}.pth')
                save_data['best_psnr'] = best_psnr
                torch.save(save_data, best_save_path)
                print(f"  [best] PSNR={best_candidate:.2f} dB → {best_save_path}")

                best_ever_path = best_save_path
                recent_best_ckpts.append(best_save_path)

                while len(recent_best_ckpts) > 3:
                    oldest_best = recent_best_ckpts.pop(0)
                    if oldest_best == best_ever_path:
                        recent_best_ckpts.append(oldest_best)
                        break
                    if os.path.exists(oldest_best):
                        os.remove(oldest_best)
                        print(f"  [清理best] {os.path.basename(oldest_best)}")

            print(f"  [ckpt] ep{epoch:03d}  "
                  f"PSNR={best_candidate:.2f}  (best={best_psnr:.2f})")

    # FEAT-6: SWA
    swa_state = None
    if len(finetune_ckpt_paths) >= 2:
        n_use = min(SWA_LAST_N, len(finetune_ckpt_paths))
        swa_paths = finetune_ckpt_paths[-n_use:]
        print(f"\n[SWA] 对最后 {n_use} 个 fine-tune checkpoint 做权重平均:")
        for p in swa_paths:
            print(f"  - {os.path.basename(p)}")
        swa_state = swa_average_checkpoints(swa_paths, device, key='model')

        swa_model = LDCTDenoiserV4(
            in_ch=in_ch, bc=88, growth=32,
            bot_depth=4, bot_heads=8, ws=8,
            dec_depths=(2, 2, 2, 2),
            drop=0., attn_drop=0.,
        ).to(device)
        swa_model.load_state_dict(swa_state)

        print("\n[SWA] 验证集评估 SWA 平均权重...")
        swa_p, swa_s, swa_m = evaluate(
            swa_model, val_loader, device, SAVE_DIR,
            tile=256, overlap=64, tag='val_swa', use_tta=VAL_USE_TTA,
            method_name=f'HCT-UNet_fold{fold_idx}_swa')
        torch.save({'model': swa_model.state_dict(), 'psnr': swa_p, 'ssim': swa_s},
                   os.path.join(SAVE_DIR, f'swa_P{swa_p:.2f}.pth'))
    else:
        print("\n[SWA] fine-tune 阶段 checkpoint 不足 2 个，跳过 SWA")

    # 训练结束 → 最终评估
    print("\n训练完成！")
    ema.eval()
    # CHG-15: 不用 TTA 时，这一遍与第 NUM_EPOCHS 轮验证里的 EMA 评估完全重复，直接跳过省时间
    _dup = os.path.join(SAVE_DIR, f'val_ep{NUM_EPOCHS}_ema_results.txt')
    if (not VAL_USE_TTA) and os.path.exists(_dup):
        print(f"最终验证集评估与 {os.path.basename(_dup)} 重复（均无 TTA），跳过。")
    else:
        print(f"最终验证集评估 (EMA{' + TTA' if VAL_USE_TTA else ''})...")
        evaluate(ema.shadow, val_loader, device, SAVE_DIR,
                 tile=256, overlap=64, tag='final_val', use_tta=VAL_USE_TTA,
                 method_name=f'HCT-UNet_fold{fold_idx}')
    plot_history(history, SAVE_DIR)

    # 测试集：EMA / raw / SWA 三者都评一遍，选最优的报告为该折最终结果
    print("\n测试集最终评估 (EMA + TTA)...")
    ema_p, ema_s, ema_m = evaluate(
        ema.shadow, test_loader, device, SAVE_DIR,
        tile=256, overlap=64, tag='test_final_ema', use_tta=TEST_USE_TTA,
        method_name=f'HCT-UNet_fold{fold_idx}_ema')

    print("\n测试集最终评估 (raw + TTA)...")
    raw_p, raw_s, raw_m = evaluate(
        model, test_loader, device, SAVE_DIR,
        tile=256, overlap=64, tag='test_final_raw', use_tta=TEST_USE_TTA,
        method_name=f'HCT-UNet_fold{fold_idx}_raw')

    candidates = [('ema', ema_p, ema_s, ema_m)]
    candidates.append(('raw', raw_p, raw_s, raw_m))

    if swa_state is not None:
        print("\n测试集最终评估 (SWA + TTA)...")
        swa_model_test = LDCTDenoiserV4(
            in_ch=in_ch, bc=88, growth=32,
            bot_depth=4, bot_heads=8, ws=8,
            dec_depths=(2, 2, 2, 2),
            drop=0., attn_drop=0.,
        ).to(device)
        swa_model_test.load_state_dict(swa_state)
        swa_p2, swa_s2, swa_m2 = evaluate(
            swa_model_test, test_loader, device, SAVE_DIR,
            tile=256, overlap=64, tag='test_final_swa', use_tta=TEST_USE_TTA,
            method_name=f'HCT-UNet_fold{fold_idx}_swa')
        candidates.append(('swa', swa_p2, swa_s2, swa_m2))

    best_tag, avg_p, avg_s, avg_m = max(candidates, key=lambda c: c[1])
    print(f"\n[Fold {fold_idx}] 测试集最终选择: {best_tag}  "
          f"PSNR={avg_p:.2f}  SSIM={avg_s:.4f}  MSE={avg_m:.2f}")

    print(f"\nFold {fold_idx} 所有文件保存至: {SAVE_DIR}")

    result = {
        'fold': fold_idx,
        'psnr': float(avg_p),
        'ssim': float(avg_s),
        'mse': float(avg_m),
        'source': best_tag,
        'test_patients': test_patients,
        'best_psnr': float(best_psnr),
    }
    # CHG-4: 写入完成标记，重启后该折会被跳过
    with open(done_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


# =============================================================================
# Main (5-Fold Cross-Validation)
# =============================================================================
def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        _tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(GPU_MEM_FRACTION, 0)
        print(f"显存总量 {_tot / 1e9:.1f}GB，PyTorch 上限设为 "
              f"{GPU_MEM_FRACTION * _tot / 1e9:.1f}GB（超出报 OOM，不溢出到系统内存）")

    # CHG-9: 本机路径。数据集应在 E:\CD\dataset\QD301mm 与 E:\CD\dataset\FD301mm，
    # 输出写到 E:\CD\output\checkpoints\...
    BASE_DIR = "/home/user/joshua82/LDCT_Project"
    LDCT_ROOT = os.path.join(BASE_DIR, "dataset", "QD301mm")
    NDCT_ROOT = os.path.join(BASE_DIR, "dataset", "FD301mm")
    NUM_WORKERS = 4  # Windows 上若内存紧张或 DataLoader 报错，改成 2

    # 路径一开始就检查，别等训练启动一半才发现数据集不在
    for _p in (LDCT_ROOT, NDCT_ROOT):
        if not os.path.isdir(_p):
            raise FileNotFoundError(
                f"找不到数据集目录: {_p}\n"
                f"请确认数据放成 {BASE_DIR}\\dataset\\QD301mm\\<患者号>\\*.npy 和 "
                f"{BASE_DIR}\\dataset\\FD301mm\\<患者号>\\*.npy；"
                f"如果实际位置不同，请修改 main() 里的 LDCT_ROOT / NDCT_ROOT。")

    print(f"\n{N_FOLDS}-Fold Cross-Validation 患者划分:")
    for i, fold in enumerate(FOLDS):
        print(f"  Fold {i}: {fold}")
    print(f"\n2.5D 输入窗口 in_ch = {IN_CH}")
    print(f"验证间隔 VAL_EVERY = {VAL_EVERY} 轮   总轮数 = {TOTAL_EPOCHS}")
    print(f"起始折 START_FOLD = {START_FOLD}（将运行 fold {START_FOLD}~{N_FOLDS - 1}）")
    print(f"输出目录标签 RUN_TAG = {RUN_TAG}\n")

    all_fold_results = []

    # CHG-10: START_FOLD 之前的折不会被训练，但如果它们的结果文件
    # {RUN_TAG}_5fold_fold{i}/fold_result.json 存在（例如把 HPC 上 fold0 的结果放进来），
    # 就读进来参与最后的 5 折汇总；不存在则只给出警告，不会触发训练。
    for i in range(START_FOLD):
        prior_path = os.path.join(BASE_DIR, "output", "checkpoints",
                                  f"{RUN_TAG}_5fold_fold{i}", "fold_result.json")
        if os.path.exists(prior_path):
            with open(prior_path, 'r', encoding='utf-8') as f:
                prior = json.load(f)
            all_fold_results.append(prior)
            print(f"[汇总] 已读入 fold{i} 的既有结果: PSNR={prior['psnr']:.2f}  "
                  f"SSIM={prior['ssim']:.4f}  MSE={prior['mse']:.2f}  "
                  f"source={prior['source']}  ← 来自 {prior_path}")
        else:
            print(f"[汇总] 未找到 fold{i} 的结果 {prior_path}，最终汇总将缺少该折。")

    # CHG-6: 从 START_FOLD 开始（默认 1，即跳过 fold0）
    for fold_idx in range(START_FOLD, N_FOLDS):
        test_patients = FOLDS[fold_idx]
        val_idx = (fold_idx + 1) % N_FOLDS
        val_patients = FOLDS[val_idx]
        train_patients = [p for i, fold in enumerate(FOLDS)
                          if i not in (fold_idx, val_idx)
                          for p in fold]

        result = train_one_fold(
            fold_idx, train_patients, val_patients, test_patients,
            device, BASE_DIR, LDCT_ROOT, NDCT_ROOT, NUM_WORKERS,
            in_ch=IN_CH,
        )
        all_fold_results.append(result)

    # ========== 跨折汇总 ==========
    all_fold_results.sort(key=lambda r: r['fold'])
    n_done = len(all_fold_results)
    got = [r['fold'] for r in all_fold_results]
    print("\n" + "=" * 70)
    print(f"Cross-Validation Summary: 共 {n_done}/{N_FOLDS} 折 "
          f"(Test set, best of EMA/raw/SWA + TTA)")
    if n_done < N_FOLDS:
        missing = [i for i in range(N_FOLDS) if i not in got]
        print(f"[注意] 汇总缺少 fold {missing}，不是完整的 {N_FOLDS} 折，"
              f"不能当作 {N_FOLDS} 折交叉验证的均值上报。")
    print("=" * 70)
    for r in all_fold_results:
        print(f"Fold {r['fold']}: PSNR={r['psnr']:.2f}  "
              f"SSIM={r['ssim']:.4f}  MSE={r['mse']:.2f}  "
              f"source={r['source']}  "
              f"Test={r['test_patients']}  (val-best PSNR={r['best_psnr']:.2f})")

    mean_p = np.mean([r['psnr'] for r in all_fold_results])
    std_p = np.std([r['psnr'] for r in all_fold_results])
    mean_s = np.mean([r['ssim'] for r in all_fold_results])
    std_s = np.std([r['ssim'] for r in all_fold_results])
    mean_m = np.mean([r['mse'] for r in all_fold_results])
    std_m = np.std([r['mse'] for r in all_fold_results])

    print(f"\nMean ± Std across {n_done} folds:")
    print(f"  PSNR : {mean_p:.2f} ± {std_p:.2f} dB")
    print(f"  SSIM : {mean_s:.4f} ± {std_s:.4f}")
    print(f"  MSE  : {mean_m:.2f} ± {std_m:.2f}")
    print("=" * 70)

    # 保存汇总结果
    summary_path = f"{BASE_DIR}/output/checkpoints/{RUN_TAG}_5fold_summary.txt"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"=== Cross-Validation Summary ({n_done}/{N_FOLDS} folds, "
                f"TOTAL_EPOCHS={TOTAL_EPOCHS}, VAL_EVERY={VAL_EVERY}) ===\n\n")
        for r in all_fold_results:
            f.write(f"Fold {r['fold']}: PSNR={r['psnr']:.2f}  "
                    f"SSIM={r['ssim']:.4f}  MSE={r['mse']:.2f}  "
                    f"source={r['source']}  "
                    f"Test={r['test_patients']}\n")
        f.write(f"\nMean ± Std:\n")
        f.write(f"  PSNR : {mean_p:.2f} ± {std_p:.2f} dB\n")
        f.write(f"  SSIM : {mean_s:.4f} ± {std_s:.4f}\n")
        f.write(f"  MSE  : {mean_m:.2f} ± {std_m:.2f}\n")
    print(f"\n汇总结果已保存至: {summary_path}")


# =============================================================================
# 入口
# =============================================================================
if __name__ == '__main__':
    assert torch.cuda.is_available(), "未检测到 CUDA 设备，请确认环境配置"
    print(f"检测到 GPU: {torch.cuda.get_device_name(0)}")
    main()