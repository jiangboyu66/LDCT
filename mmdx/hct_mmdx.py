"""
HCT-MMDx：去噪置信度引导的低剂量 CT 多模态病情诊断模型（第二阶段）
==========================================================================
第一阶段：HCT-UNet（hct_final.py 里的 LDCTDenoiserV6）把 LDCT 去噪成接近 NDCT 的图像。
第二阶段（本文件）：以去噪后的 CT 为主模态，联合临床表格、文本（报告/主诉）、扫描剂量信息判断病情。

设计要点（每一条后面括号里是主要参考的文献，编号对应《文献综述与设计说明》）
  M1 去噪置信度引导注意力 DCGA：每个像素的去噪不确定度在 token 池化时作为注意力偏置，
     压低"可能被去噪抹掉/编造"区域的权重。                                         （创新点 C1；动机来自 [17]）
     v2：不确定度默认由 DenoiseErrorHead 直接预测期望绝对误差 E|去噪 − NDCT|（Mayo 配对数据 + Laplace NLL
     监督），也可用权重快照集成的标准差；旧的 "TTA 方差 + 残差" 只留作消融。尺度固定为 20 HU，不再按每例归一化。
  M2 多窗位输入：肺窗 / 纵隔窗 / 骨窗三通道，而不是单一归一化 HU。                   （[1][2][5]）
  M3 复用 HCT 编码器：可直接加载第一阶段 RRDB 编码器权重做切片特征提取。               （[6] 基础模型特征迁移）
  M4 超网络临床先验注入 HyperFiLM：临床表格生成图像特征的逐通道缩放/偏置，零初始化。    （[9]；创新点 C2）
  M5 FT-Transformer 式表格 token，缺失值用可学习 [MISS] token，不做均值填补。           （[10][11]）
  M6 共享-特有解耦表示 + 缺失模态用共享表示补全。                                      （[12][13][14]；创新点 C3）
  M7 统一多模态 Transformer（模态类型嵌入 + 可学习缺失模态 token）。                     （[8][15]）
  M8 证据深度学习 + Dempster-Shafer 融合：每个模态给出 Dirichlet 观点，缺失模态即"完全不确定"。（[16]；创新点 C3）
  M9 多任务头：主诊断（单标签）+ 多标签异常 + 离散时间风险（1..T 年）+ 语义属性辅助。    （[4][5][18]）
  M10 同时模态丢弃训练：每个 batch 对多种模态组合同时监督，并做组合间一致性蒸馏。        （[15]）
  M11 诊断驱动的闭环微调：诊断损失回传到 HCT 解码末端，用锚定损失限制去噪质量下降。     （创新点 C4）
  M12 剂量 token：剂量水平作为条件输入，模型知道"这张图原本有多噪"。                   （创新点 C5）

v2 优化（对应设计文档"优化记录"一节）
  O1 文本防泄露：监督阶段只允许 主诉 / 病史 / 转诊 / 既往报告；当次报告只用于预训练；检查文本时间早于 CT；
     提供原始文本关键词扫描 scan_text_leakage。
  O2 去噪误差头 DenoiseErrorHead + 快照集成（见 M1）；eval_error_head 给出 Spearman 相关与校准表。
  O3 DS 融合去重计数：单模态证据头只看"特有"表示；每个观点乘以随样本变化的可学习可靠性折扣；
     输出模态冲突度；提供温度缩放、ECE、split conformal 预测集合。
  O7 HCT 冻结阶段离线缓存去噪图 / 不确定度 / 编码器特征（cache_hct_outputs + CachedCTDataset）。
  另：修复补齐出来的空切片参与切片间注意力和融合的问题（slice_pad）。

运行冒烟测试（CPU 即可）：
    python hct_mmdx.py --smoke
    python hct_mmdx.py --smoke --with-hct /path/to/hct_final.py   # 用真实 HCT 结构（小尺寸）测试桥接

依赖：torch；可选 scikit-image（投影域 LDCT 模拟）。
"""
import os
import sys
import math
import argparse
import importlib.util
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# =============================================================================
# 配置
# =============================================================================
CFG = dict(
    # 与 HCT 第一阶段保持一致
    hu_range=(-1000.0, 1500.0),        # HCT 输入/输出的 HU 截断范围，网络内是 [-1, 1]
    hct_in_ch=5,                       # HCT 的 2.5D 窗口
    # 多窗位（WL/WW 换算成 [lo, hi]）
    windows=((-1350., 150.),           # 肺窗 WL -600 / WW 1500
             (-160., 240.),            # 纵隔窗 WL 40 / WW 400
             (-450., 1050.)),          # 骨窗 WL 300 / WW 1500
    # 模型
    dim=256, heads=8, slice_depth=2, fuse_depth=4, tab_depth=2, drop=0.1,
    max_slices=64,                     # 每个病例最多取多少张切片（均匀采样）
    n_classes=3,                       # 主诊断类别数（例：正常 / 良性 / 恶性）
    n_multilabel=18,                   # 多标签异常（CT-RATE 的 18 类）
    n_years=6,                         # 离散时间风险（Sybil 的 1–6 年）
    n_attr=8,                          # 语义属性辅助（如结节形态、边缘、密度等）
    text_dim=768,                      # 文本编码器输出维度（冻结的 BiomedCLIP / PubMedBERT 等）
    # DCGA
    unc_tau=1.0, unc_alpha=1.0,        # conf = exp(-alpha * u / tau)
    unc_mode='error_head',             # 优化 2：'error_head' | 'ensemble' | 'tta_residual'（旧版，仅消融）
    unc_ref_hu=20.0,                   # 不确定度的固定参考尺度（HU），u = 预测误差 / 20 HU
    # 证据融合（优化 3）：'discounted' 单模态特有头 + 融合头、可学习可靠性折扣；'fused_only' / 'plain' 仅消融
    ds_mode='discounted',
    # 损失权重
    w_cls=1.0, w_ml=0.5, w_surv=0.5, w_attr=0.2, w_dis=0.1, w_con=0.1, w_kd=0.2,
    w_anchor=1.0,                      # 闭环微调时去噪锚定损失
    edl_anneal_steps=2000,             # 证据损失 KL 项退火步数
)


# =============================================================================
# 第一阶段桥接：HCT 去噪 + 去噪不确定度
# =============================================================================
def load_hct_module(path):
    """按文件路径导入 hct_final.py，避免依赖 sys.path。"""
    spec = importlib.util.spec_from_file_location('hct_final', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TTA = [
    (lambda x: x, lambda x: x),
    (lambda x: torch.flip(x, [-1]), lambda x: torch.flip(x, [-1])),
    (lambda x: torch.flip(x, [-2]), lambda x: torch.flip(x, [-2])),
    (lambda x: torch.rot90(x, 1, [-2, -1]), lambda x: torch.rot90(x, -1, [-2, -1])),
    (lambda x: torch.rot90(x, 2, [-2, -1]), lambda x: torch.rot90(x, -2, [-2, -1])),
    (lambda x: torch.rot90(x, 3, [-2, -1]), lambda x: torch.rot90(x, -3, [-2, -1])),
    (lambda x: torch.flip(torch.rot90(x, 1, [-2, -1]), [-1]),
     lambda x: torch.rot90(torch.flip(x, [-1]), -1, [-2, -1])),
    (lambda x: torch.flip(torch.rot90(x, 1, [-2, -1]), [-2]),
     lambda x: torch.rot90(torch.flip(x, [-2]), -1, [-2, -1])),
]


def make_25d_windows(vol, in_ch):
    """vol: (D, H, W) → (D, in_ch, H, W)，首尾切片用边缘复制补齐。"""
    half = in_ch // 2
    idx = torch.arange(vol.shape[0]).unsqueeze(1) + torch.arange(-half, half + 1).unsqueeze(0)
    idx = idx.clamp(0, vol.shape[0] - 1)
    return vol[idx]


class DenoiseErrorHead(nn.Module):
    """优化 2：直接预测去噪误差（替代 TTA 方差 + 残差的启发式不确定度）。

    输入：LDCT 2.5D 窗口、去噪结果、|中心 LD − 去噪|、快照集成标准差（没有时全 0）。
    输出：log b，b 是每个像素期望绝对误差 E|去噪 − NDCT| 的估计（Laplace 尺度参数）。
    训练：在 Mayo 配对数据上用 Laplace NLL：|den − nd| / b + log b，HCT 冻结。
    注意要在 HCT 没训练过的病人上训练（建议用 HCT 的验证集病人），否则 HCT 在训练集上误差偏小，
    误差头会学成"过度自信"。"""

    def __init__(self, in_ch=5, width=32):
        super().__init__()
        c = in_ch + 3
        w = width
        self.e1 = nn.Sequential(nn.Conv2d(c, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(),
                                nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.GELU())
        self.e3 = nn.Sequential(nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1), nn.GELU(),
                                nn.Conv2d(4 * w, 4 * w, 3, padding=1), nn.GELU())
        self.u2 = nn.Sequential(nn.Conv2d(6 * w, 2 * w, 3, padding=1), nn.GELU())
        self.u1 = nn.Sequential(nn.Conv2d(3 * w, w, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(w, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, math.log(0.01))     # 初值 ≈ 12.5 HU

    def forward(self, ld_win, den, ens_std):
        c = ld_win.shape[1] // 2
        x = torch.cat([ld_win, den, (ld_win[:, c:c + 1] - den).abs(), ens_std], 1)
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        g2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False), f2], 1))
        g1 = self.u1(torch.cat([F.interpolate(g2, size=f1.shape[-2:], mode='bilinear', align_corners=False), f1], 1))
        return self.out(g1).clamp(-12, 2)                     # log b


def laplace_nll(log_b, den, nd):
    return ((den - nd).abs() * torch.exp(-log_b) + log_b).mean()


class HCTBridge(nn.Module):
    """包装训练好的 LDCTDenoiserV6，输出去噪结果和去噪不确定度。

    unc_mode（优化 2）：
      'error_head'   DenoiseErrorHead 预测的期望绝对误差 b（默认，需要先 train_error_head）
      'ensemble'     多个权重快照（+ 可选 TTA）的输出标准差
      'tta_residual' 旧版：TTA 标准差 + β·|LD − 去噪|（只留作消融）
    不确定度统一除以固定参考值 unc_ref（unc_ref_hu 换算到归一化单位），而不是每例自己的分位数，
    这样不同病例之间的数值可以比较（旧版按每例 99 分位归一化，会把"整体都很差"的病例也拉到同一尺度）。

    extra_denoisers：其余权重快照（例如 last.pth 的 model 与 ema、best.pth、swa.pth；
    若想要更多快照，第一阶段训练时设 keep_swa_snapshots=True 保留 fine-tune 的 6 个快照）。
    train_last=True 时只放开主去噪器 dec1 + head（M11 闭环微调），其余冻结。"""

    def __init__(self, denoiser, in_ch=5, extra_denoisers=(), n_tta=1, err_head=None,
                 unc_mode='error_head', unc_ref_hu=20.0, hu_range=(-1000., 1500.), beta=0.5, train_last=False):
        super().__init__()
        self.net = denoiser
        self.extras = nn.ModuleList(list(extra_denoisers))
        self.err_head = err_head
        self.in_ch, self.n_tta, self.beta = in_ch, n_tta, beta
        if unc_mode == 'error_head' and err_head is None:
            raise ValueError("unc_mode='error_head' 需要传入 err_head（先用 train_error_head 训练）")
        if unc_mode == 'ensemble' and not len(self.extras) and n_tta <= 1:
            raise ValueError("unc_mode='ensemble' 需要 extra_denoisers 或 n_tta > 1")
        self.unc_mode = unc_mode
        self.unc_ref = unc_ref_hu / (hu_range[1] - hu_range[0]) * 2      # HU → 归一化单位
        for m in list(self.extras) + ([err_head] if err_head is not None else []):
            for p in m.parameters():
                p.requires_grad_(False)
        self.set_train_last(train_last)

    def set_train_last(self, flag):
        self.train_last = flag
        for p in self.net.parameters():
            p.requires_grad_(False)
        if flag:
            for name in ('dec1', 'head'):
                if hasattr(self.net, name):
                    for p in getattr(self.net, name).parameters():
                        p.requires_grad_(True)

    @staticmethod
    def _run(net, x, chunk=8):
        return torch.cat([net(x[i:i + chunk]) for i in range(0, x.shape[0], chunk)], 0)

    @torch.no_grad()
    def ensemble_std(self, win, den_main):
        """快照集成 + TTA 的标准差，(N,1,H,W)。只有一个预测时返回 0。"""
        preds = [den_main]
        for net in self.extras:
            preds.append(self._run(net, win))
        for fwd, inv in TTA[1:self.n_tta]:
            preds.append(inv(self._run(self.net, fwd(win))))
        if len(preds) == 1:
            return torch.zeros_like(den_main)
        return torch.stack(preds, 0).std(0)

    def forward_windows(self, win):
        """win: (N, in_ch, H, W) → den (N,H,W), unc (N,H,W)（单位：unc_ref 的倍数）。"""
        grad_ok = self.train_last and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad_ok):
            den = self._run(self.net, win)                   # 主输出（闭环时带梯度）
        with torch.no_grad():                                # 不确定度只作为置信度，不回传梯度
            d0 = den.detach()
            std = self.ensemble_std(win, d0)
            if self.unc_mode == 'error_head':
                unc = torch.exp(self.err_head(win, d0, std))
            elif self.unc_mode == 'ensemble':
                unc = std
            else:
                c = self.in_ch // 2
                unc = std + self.beta * (win[:, c:c + 1] - d0).abs()
            unc = (unc / self.unc_ref).clamp(0, 10)
        return den.squeeze(1).clamp(-1, 1), unc.squeeze(1)

    def forward(self, ld_vol, slice_idx=None):
        win = make_25d_windows(ld_vol, self.in_ch)
        if slice_idx is not None:
            win = win[slice_idx]
        return self.forward_windows(win)


def train_error_head(bridge, err_head, pairs, steps=2000, lr=2e-4, device='cpu', log_every=200):
    """在 (ld_window, nd) 配对数据上训练误差头。pairs 是可迭代对象，每次给出
    ld (B, in_ch, H, W)、nd (B, 1, H, W)，[-1,1] 归一化——hct_final.LDCTDataset 直接可用。
    HCT（含快照）全部冻结，只训练 err_head。"""
    err_head.to(device).train()
    for p in err_head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(err_head.parameters(), lr=lr, weight_decay=1e-4)
    it, step, hist = iter(pairs), 0, []
    while step < steps:
        try:
            ld, nd = next(it)
        except StopIteration:
            it = iter(pairs)
            ld, nd = next(it)
        ld, nd = ld.to(device), nd.to(device)
        with torch.no_grad():
            den = bridge._run(bridge.net, ld)
            std = bridge.ensemble_std(ld, den)
        loss = laplace_nll(err_head(ld, den, std), den, nd)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
        step += 1
        if log_every and step % log_every == 0:
            print(f'[err-head] step {step}: laplace_nll={np.mean(hist[-log_every:]):.4f}')
    err_head.eval()
    for p in err_head.parameters():
        p.requires_grad_(False)
    return hist


@torch.no_grad()
def eval_error_head(bridge, err_head, pairs, hu_range=(-1000., 1500.), pool=8, n_bins=10, device='cpu'):
    """评估误差头是否"说得准"：
      · 在 pool×pool 的块上，预测误差 b 与真实 |den − nd| 的 Spearman 相关（逐像素真实误差含 NDCT 自身噪声，
        所以先做块平均）；
      · 校准表：按预测 b 分成 n_bins 组，比较每组的平均预测误差与平均真实误差（单位 HU）。
    结果可直接写进论文的"不确定度质量"一节，并与 'tta_residual'、'ensemble' 两种做法对比。"""
    scale = (hu_range[1] - hu_range[0]) / 2
    preds, trues = [], []
    for ld, nd in pairs:
        ld, nd = ld.to(device), nd.to(device)
        den = bridge._run(bridge.net, ld)
        b = torch.exp(err_head(ld, den, bridge.ensemble_std(ld, den)))
        preds.append(F.avg_pool2d(b, pool).flatten().cpu() * scale)
        trues.append(F.avg_pool2d((den - nd).abs(), pool).flatten().cpu() * scale)
    p, t = torch.cat(preds), torch.cat(trues)
    rank = lambda v: torch.argsort(torch.argsort(v)).float()
    rp, rt = rank(p), rank(t)
    spearman = float(((rp - rp.mean()) * (rt - rt.mean())).mean() / (rp.std() * rt.std() + 1e-8))
    edges = torch.quantile(p, torch.linspace(0, 1, n_bins + 1))
    table = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p <= edges[i + 1])
        if m.any():
            table.append((float(p[m].mean()), float(t[m].mean()), int(m.sum())))
    return dict(spearman=spearman, calib=table)


class TinyDenoiser(nn.Module):
    """冒烟测试用的替身（没有 hct_final.py 时）。结构上也是"残差 + 零初始化头"。"""

    def __init__(self, in_ch=5):
        super().__init__()
        self.dec1 = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1), nn.GELU())
        self.head = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.c = in_ch // 2

    def forward(self, x):
        return x[:, self.c:self.c + 1] + self.head(self.dec1(x))


# =============================================================================
# 预处理：多窗位 / LDCT 模拟
# =============================================================================
def norm_to_hu(x, hu_range):
    lo, hi = hu_range
    return (x + 1) * 0.5 * (hi - lo) + lo


def multi_window(x_norm, hu_range, windows):
    """x_norm: (..., H, W) [-1,1] → (..., n_win, H, W) 各窗位映射到 [0,1]。"""
    hu = norm_to_hu(x_norm, hu_range)
    chans = [((hu - lo) / (hi - lo)).clamp(0, 1) for lo, hi in windows]
    return torch.stack(chans, -3)


def simulate_ldct(hu_slice, dose_fraction=0.25, I0=1.5e5, mu_water=0.0192, n_angles=720, seed=None):
    """投影域低剂量模拟（Poisson 光子噪声 + 电子噪声），用于在有诊断标签但没有低剂量扫描的数据集
    （如 LIDC-IDRI、CT-RATE）上生成 LDCT，再送入 HCT 去噪。需要 scikit-image。
    hu_slice: (H, W) numpy，HU；返回同尺寸 HU。像素间距按 1 mm 近似，严格实验请换成真实几何。"""
    from skimage.transform import radon, iradon
    rng = np.random.default_rng(seed)
    mu = np.clip(mu_water * (1 + hu_slice / 1000.0), 0, None)          # 1/mm
    theta = np.linspace(0., 180., n_angles, endpoint=False)
    sino = radon(mu, theta=theta, circle=False)                         # 线积分
    I = I0 * dose_fraction * np.exp(-sino)
    I_noisy = rng.poisson(I).astype(np.float64) + rng.normal(0, 10.0, I.shape)
    sino_n = -np.log(np.clip(I_noisy, 1.0, None) / (I0 * dose_fraction))
    rec = iradon(sino_n, theta=theta, circle=False, output_size=hu_slice.shape[0], filter_name='ramp')
    return (rec / mu_water - 1) * 1000.0


# =============================================================================
# 通用模块
# =============================================================================
class MLP(nn.Module):
    def __init__(self, d, hidden, out=None, drop=0.):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, out or d))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm Transformer block，支持加性注意力偏置（DCGA 用）。"""

    def __init__(self, d, heads, drop=0.):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = MLP(d, 4 * d, drop=drop)

    def forward(self, x, key_padding_mask=None, attn_bias=None):
        h = self.n1(x)
        mask = None
        if attn_bias is not None:                       # (B, Lk) → (B*heads, Lq, Lk)
            B, L = x.shape[:2]
            mask = attn_bias[:, None, None, :].expand(B, self.attn.num_heads, L, L).reshape(-1, L, L)
            if key_padding_mask is not None:
                mask = mask.masked_fill(key_padding_mask[:, None, None, :].expand(
                    B, self.attn.num_heads, L, L).reshape(-1, L, L), float('-inf'))
                key_padding_mask = None
        x = x + self.attn(h, h, h, key_padding_mask=key_padding_mask, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class AttnPool(nn.Module):
    """可学习 query 的注意力池化，支持加性偏置（log 置信度）。返回池化向量和注意力权重（可解释性）。"""

    def __init__(self, d, heads):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.q, std=0.02)
        self.heads = heads
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, bias=None, mask=None):
        B, L, d = x.shape
        k, v = self.kv(x).chunk(2, -1)
        hd = d // self.heads
        q = self.q.expand(B, -1, -1).reshape(B, 1, self.heads, hd).transpose(1, 2)
        k = k.reshape(B, L, self.heads, hd).transpose(1, 2)
        v = v.reshape(B, L, self.heads, hd).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(hd)               # (B, h, 1, L)
        if bias is not None:
            logits = logits + bias[:, None, None, :]
        if mask is not None:
            logits = logits.masked_fill(mask[:, None, None, :], float('-inf'))
        w = logits.softmax(-1)
        out = (w @ v).transpose(1, 2).reshape(B, d)
        return self.proj(out), w.mean(1).squeeze(1)


# =============================================================================
# 图像分支：切片编码 → DCGA 池化 → 切片间 Transformer
# =============================================================================
class ConvSliceEncoder(nn.Module):
    """通用 2D 切片编码器（stride 16），输入多窗位 + 不确定度通道。"""

    def __init__(self, in_ch, d):
        super().__init__()
        chs = [32, 64, 128, d]
        layers, c = [], in_ch
        for co in chs:
            layers += [nn.Conv2d(c, co, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, co), nn.GELU(),
                       nn.Conv2d(co, co, 3, padding=1, bias=False), nn.GroupNorm(8, co), nn.GELU()]
            c = co
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HCTSliceEncoder(nn.Module):
    """M3：复用 HCT 的 RRDB 编码器（可加载第一阶段权重）。输入是 LDCT 的 2.5D 窗口（与 HCT 训练时同分布，
    编码器特征本身已学会区分噪声与结构），再并联一个处理去噪图多窗位 + 不确定度的轻量 stem，两路在 1/16 分辨率相加。"""

    def __init__(self, rrdb_encoder, enc_dim, d, n_win, freeze=True):
        super().__init__()
        self.rrdb = rrdb_encoder
        if freeze:
            for p in self.rrdb.parameters():
                p.requires_grad_(False)
        self.proj = nn.Conv2d(enc_dim, d, 1)
        self.win = ConvSliceEncoder(n_win + 1, d)

    @torch.no_grad()
    def encode(self, ld_25d):
        """冻结的 RRDB 编码器特征 (N, enc_dim, H/16, W/16)，可离线缓存（优化 7）。"""
        return self.rrdb(ld_25d)[1]

    def forward(self, ld_25d, win_unc, feat=None):
        bot = feat if feat is not None else self.encode(ld_25d)
        return self.proj(bot.float()) + self.win(win_unc)


class ImageBranch(nn.Module):
    def __init__(self, cfg, hct_encoder=None, hct_enc_dim=None):
        super().__init__()
        d, n_win = cfg['dim'], len(cfg['windows'])
        self.cfg = cfg
        if hct_encoder is not None:
            self.enc = HCTSliceEncoder(hct_encoder, hct_enc_dim, d, n_win)
            self.use_hct = True
        else:
            self.enc = ConvSliceEncoder(n_win + 1, d)
            self.use_hct = False
        self.patch_pool = AttnPool(d, cfg['heads'])
        self.slice_pos = nn.Parameter(torch.zeros(1, cfg['max_slices'], d))
        nn.init.trunc_normal_(self.slice_pos, std=0.02)
        self.slice_blocks = nn.ModuleList([Block(d, cfg['heads'], cfg['drop']) for _ in range(cfg['slice_depth'])])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.unc_gamma = nn.Parameter(torch.tensor(1.0))     # 偏置强度可学习，初值 = 1

    def conf_bias(self, unc_map):
        """unc_map: (N, h, w) → log 置信度偏置 (N, h*w)；conf = exp(-α u / τ)。"""
        return -self.unc_gamma.abs() * self.cfg['unc_alpha'] * unc_map.flatten(1) / self.cfg['unc_tau']

    def forward(self, den, unc, ld_25d=None, film=None, hct_feat=None, slice_pad=None):
        """den/unc: (B, S, H, W)；ld_25d: (B, S, C, H, W)（use_hct 且没有缓存特征时需要）；
        hct_feat: (B, S, enc_dim, H/16, W/16) 离线缓存的 HCT 编码器特征（优化 7）；
        film: (gamma, beta) 各 (B, d)，来自 HyperFiLM。
        返回 tokens (B, 1+S, d)，以及 patch / slice 注意力（可解释性）。"""
        B, S, H, W = den.shape
        win = multi_window(den.reshape(B * S, H, W), self.cfg['hu_range'], self.cfg['windows'])
        x = torch.cat([win, unc.reshape(B * S, 1, H, W)], 1)
        if self.use_hct:
            f = self.enc(None if ld_25d is None else ld_25d.flatten(0, 1), x,
                         feat=None if hct_feat is None else hct_feat.flatten(0, 1))
        else:
            f = self.enc(x)                                   # (B*S, d, h, w)
        h, w = f.shape[-2:]
        if film is not None:                                  # M4：临床先验调制图像特征
            g, b = film
            f = f * (1 + g.repeat_interleave(S, 0)[:, :, None, None]) + b.repeat_interleave(S, 0)[:, :, None, None]
        u_small = F.adaptive_avg_pool2d(unc.reshape(B * S, 1, H, W), (h, w)).squeeze(1)
        tok = f.flatten(2).transpose(1, 2)                    # (B*S, hw, d)
        s_tok, patch_w = self.patch_pool(tok, bias=self.conf_bias(u_small))
        s_tok = s_tok.reshape(B, S, -1) + self.slice_pos[:, :S]
        # 切片级置信度：切片平均不确定度越高，切片间注意力越低
        s_bias = -self.unc_gamma.abs() * unc.mean((-1, -2)) / self.cfg['unc_tau']
        x = torch.cat([self.cls.expand(B, -1, -1), s_tok], 1)
        bias = torch.cat([torch.zeros(B, 1, device=x.device), s_bias], 1)
        kpm = None
        if slice_pad is not None:                              # 补齐出来的空切片不参与注意力
            kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), slice_pad], 1)
        for blk in self.slice_blocks:
            x = blk(x, key_padding_mask=kpm, attn_bias=bias)
        return x, patch_w.reshape(B, S, h, w)


# =============================================================================
# 表格 / 文本 / 剂量分支
# =============================================================================
class TabularBranch(nn.Module):
    """M5：FT-Transformer 式 tokenizer。数值特征 x_i → x_i·W_i + b_i；类别特征 → embedding；
    缺失值 → 每个特征自己的可学习 [MISS] token。"""

    def __init__(self, n_num, cat_cards, d, heads, depth, drop):
        super().__init__()
        self.n_num, self.cat_cards = n_num, list(cat_cards)
        self.num_w = nn.Parameter(torch.randn(n_num, d) * 0.02)
        self.num_b = nn.Parameter(torch.zeros(n_num, d))
        self.cat_emb = nn.ModuleList([nn.Embedding(c, d) for c in self.cat_cards])
        n_feat = n_num + len(self.cat_cards)
        self.miss = nn.Parameter(torch.randn(n_feat, d) * 0.02)
        self.feat_id = nn.Parameter(torch.randn(n_feat, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(depth)])

    def forward(self, x_num, x_cat, miss_mask):
        """x_num (B, n_num) 已标准化；x_cat (B, n_cat) long；miss_mask (B, n_feat) bool。"""
        B = x_num.shape[0]
        t_num = x_num.unsqueeze(-1) * self.num_w + self.num_b
        t_cat = [emb(x_cat[:, i].clamp_min(0)) for i, emb in enumerate(self.cat_emb)]
        t = torch.cat([t_num] + [c.unsqueeze(1) for c in t_cat], 1) if t_cat else t_num
        t = torch.where(miss_mask.unsqueeze(-1), self.miss.expand(B, -1, -1), t) + self.feat_id
        x = torch.cat([self.cls.expand(B, -1, -1), t], 1)
        for blk in self.blocks:
            x = blk(x)
        return x


class TextBranch(nn.Module):
    """文本用冻结编码器离线提取（BiomedCLIP / PubMedBERT / 中文医学 BERT 均可），这里只做投影。
    推理时如果拿不到报告，就把它当作缺失模态。"""

    def __init__(self, text_dim, d):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d))

    def forward(self, emb):          # (B, Lt, text_dim)
        return self.proj(emb)


class DoseToken(nn.Module):
    """M12：剂量 / 采集参数（如剂量比例、kVp、层厚）→ 1 个 token；同时供 HyperFiLM 使用。"""

    def __init__(self, n_in, d):
        super().__init__()
        self.net = MLP(n_in, d, d)

    def forward(self, x):
        return self.net(x).unsqueeze(1)


class HyperFiLM(nn.Module):
    """M4：由临床表格 CLS（+ 剂量）生成图像特征的 FiLM 参数。最后一层零初始化，训练起点不改变图像特征。"""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond):
        g, b = self.net(cond).chunk(2, -1)
        return torch.tanh(g), b


# =============================================================================
# 证据深度学习 + Dempster-Shafer 融合（M8）
# =============================================================================
def evidence_to_opinion(evidence):
    """evidence (B, K) ≥ 0 → belief (B, K), uncertainty (B, 1), alpha (B, K)。"""
    alpha = evidence + 1
    S = alpha.sum(-1, keepdim=True)
    return evidence / S, alpha.shape[-1] / S, alpha


def ds_combine(b1, u1, b2, u2):
    """两观点的 Dempster 组合（TMC 的简化规则）。"""
    conflict = (b1.unsqueeze(-1) * b2.unsqueeze(-2)).sum((-1, -2)) - (b1 * b2).sum(-1)
    scale = 1.0 / (1 - conflict).clamp_min(1e-6)
    b = scale.unsqueeze(-1) * (b1 * b2 + b1 * u2 + b2 * u1)
    u = scale.unsqueeze(-1) * (u1 * u2)
    return b, u


def opinion_to_alpha(b, u):
    K = b.shape[-1]
    S = K / u.clamp_min(1e-6)
    return b * S + 1


def discount(b, u, r):
    """Shafer 折扣：可靠性 r 越低，观点越接近"完全不确定"。b' = r·b，u' = 1 − r·(1 − u)。"""
    return r * b, 1 - r * (1 - u)


def edl_loss(alpha, y, step, anneal_steps):
    """Sensoy et al. 的期望交叉熵 + 退火 KL（把错误类别的证据推向 0）。"""
    K = alpha.shape[-1]
    y1 = F.one_hot(y, K).float()
    S = alpha.sum(-1, keepdim=True)
    ce = (y1 * (torch.digamma(S) - torch.digamma(alpha))).sum(-1)
    a_t = y1 + (1 - y1) * alpha
    S_t = a_t.sum(-1, keepdim=True)
    kl = (torch.lgamma(S_t.squeeze(-1)) - math.lgamma(K) - torch.lgamma(a_t).sum(-1)
          + ((a_t - 1) * (torch.digamma(a_t) - torch.digamma(S_t))).sum(-1))
    lam = min(1.0, step / max(1, anneal_steps))
    return (ce + lam * kl).mean()


# =============================================================================
# 主模型
# =============================================================================
MODALITIES = ('img', 'tab', 'txt')


class HCTMMDx(nn.Module):
    def __init__(self, cfg, n_num, cat_cards, n_dose=3, hct_encoder=None, hct_enc_dim=None):
        super().__init__()
        d, K = cfg['dim'], cfg['n_classes']
        self.cfg = cfg
        self.img = ImageBranch(cfg, hct_encoder, hct_enc_dim)
        self.tab = TabularBranch(n_num, cat_cards, d, cfg['heads'], cfg['tab_depth'], cfg['drop'])
        self.txt = TextBranch(cfg['text_dim'], d)
        self.dose = DoseToken(n_dose, d)
        self.film = HyperFiLM(d)
        # M6 共享-特有解耦：共享投影跨模态共用权重，特有投影各模态独立
        self.shared = MLP(d, d, d)
        self.specific = nn.ModuleDict({m: MLP(d, d, d) for m in MODALITIES})
        # M7 统一融合 Transformer
        self.type_emb = nn.Parameter(torch.randn(len(MODALITIES) + 2, d) * 0.02)  # img,tab,txt,dose,fuse
        self.miss_tok = nn.Parameter(torch.randn(len(MODALITIES), 1, d) * 0.02)
        self.fuse_cls = nn.Parameter(torch.zeros(1, 1, d))
        self.fuse_blocks = nn.ModuleList([Block(d, cfg['heads'], cfg['drop']) for _ in range(cfg['fuse_depth'])])
        self.norm = nn.LayerNorm(d)
        # M8 证据头（优化 3）：单模态头只看该模态的"特有"表示，共享信息只由融合头负责，
        # 避免同一信息在 DS 组合里被重复计数。
        self.ev_uni = nn.ModuleDict({m: nn.Linear(d, K) for m in MODALITIES})
        self.ev_fuse = nn.Linear(d, K)
        # 每个观点的可靠性折扣 r ∈ (0,1)，随样本变化；融合观点初值 ≈ 0.88，单模态 ≈ 0.5
        self.rel = nn.ModuleDict({m: nn.Linear(2 * d, 1) for m in MODALITIES + ('fuse',)})
        for m, r in self.rel.items():
            nn.init.zeros_(r.weight)
            nn.init.constant_(r.bias, 2.0 if m == 'fuse' else 0.0)
        # M9 多任务头
        self.ml_head = nn.Linear(d, cfg['n_multilabel'])
        self.haz_head = nn.Linear(d, cfg['n_years'])
        self.attr_head = nn.Linear(d, cfg['n_attr'])

    # ---------------------------------------------------------------
    def forward(self, batch, present=None):
        """batch 字段：
            den (B,S,H,W), unc (B,S,H,W), [ld_25d (B,S,C,H,W)]
            x_num (B,n_num), x_cat (B,n_cat), tab_miss (B,n_feat) bool
            txt (B,Lt,text_dim), txt_mask (B,Lt) bool (True=padding)
            dose (B,n_dose)
            has_tab (B,) bool, has_txt (B,) bool   —— 数据层面是否存在
        present: dict{模态: bool}，训练时用于模态丢弃（M10）；None = 全部按数据存在情况使用。"""
        cfg = self.cfg
        B = batch['den'].shape[0]
        dev = batch['den'].device
        present = present or {}
        has = {
            'img': torch.ones(B, dtype=torch.bool, device=dev) & present.get('img', True),
            'tab': batch['has_tab'] & present.get('tab', True),
            'txt': batch['has_txt'] & present.get('txt', True),
        }

        dose_tok = self.dose(batch['dose'])                               # (B,1,d)
        tab_tok = self.tab(batch['x_num'], batch['x_cat'], batch['tab_miss'])
        # HyperFiLM 条件 = 表格 CLS（缺失时置 0）+ 剂量
        cond = tab_tok[:, 0] * has['tab'].unsqueeze(-1).float() + dose_tok[:, 0]
        img_tok, patch_w = self.img(batch['den'], batch['unc'], batch.get('ld_25d'), film=self.film(cond),
                                    hct_feat=batch.get('hct_feat'), slice_pad=batch.get('slice_pad'))
        txt_tok = self.txt(batch['txt'])

        toks = {'img': img_tok, 'tab': tab_tok, 'txt': txt_tok}
        cls = {m: toks[m][:, 0] if m != 'txt' else self._masked_mean(txt_tok, batch['txt_mask']) for m in MODALITIES}

        # ---- M6 共享 / 特有 ----
        sh = {m: self.shared(cls[m]) for m in MODALITIES}
        sp = {m: self.specific[m](cls[m]) for m in MODALITIES}
        # 缺失模态的共享表示用在场模态共享表示的均值补全（DrFuse 思路）
        hm = torch.stack([has[m].float() for m in MODALITIES], 1)            # (B,M)
        sh_stack = torch.stack([sh[m] for m in MODALITIES], 1)                 # (B,M,d)
        sh_mean = (sh_stack * hm.unsqueeze(-1)).sum(1) / hm.sum(1, keepdim=True).clamp_min(1)
        sh_fill = {m: torch.where(has[m].unsqueeze(-1), sh[m], sh_mean) for m in MODALITIES}

        # ---- M7 统一融合 ----
        seq, pad = [self.fuse_cls.expand(B, -1, -1) + self.type_emb[-1]], [torch.zeros(B, 1, dtype=torch.bool, device=dev)]
        for i, m in enumerate(MODALITIES):
            t = toks[m] + self.type_emb[i]
            miss = (~has[m]).view(B, 1, 1)
            # 缺失模态：整段替换成可学习缺失 token，并把除第一个以外的位置 mask 掉
            t = torch.where(miss, self.miss_tok[i].expand(B, t.shape[1], -1) + self.type_emb[i], t)
            p = torch.zeros(B, t.shape[1], dtype=torch.bool, device=dev)
            if m == 'txt':
                p = batch['txt_mask'].clone()
            elif m == 'img' and batch.get('slice_pad') is not None:   # 补齐的空切片 token 不参与融合
                p = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), batch['slice_pad']], 1)
            p = torch.where(miss.view(B, 1), torch.ones_like(p), p)
            p[:, 0] = False
            seq.append(t)
            pad.append(p)
        seq.append(dose_tok + self.type_emb[len(MODALITIES)])
        pad.append(torch.zeros(B, 1, dtype=torch.bool, device=dev))
        x, kpm = torch.cat(seq, 1), torch.cat(pad, 1)
        for blk in self.fuse_blocks:
            x = blk(x, key_padding_mask=kpm)
        z = self.norm(x[:, 0])

        # ---- M8 证据融合（优化 3）----
        ds_mode = cfg.get('ds_mode', 'discounted')
        b_f, u_f, a_f = evidence_to_opinion(F.softplus(self.ev_fuse(z)))
        alphas_uni, rel = {}, {}
        ops = []
        for m in MODALITIES:
            _, _, a_m = evidence_to_opinion(F.softplus(self.ev_uni[m](sp[m])))
            alphas_uni[m] = a_m
            b_m, u_m, _ = evidence_to_opinion(a_m - 1)
            if ds_mode == 'discounted':
                r = torch.sigmoid(self.rel[m](torch.cat([z, sp[m]], -1)))
                b_m, u_m = discount(b_m, u_m, r)
                rel[m] = r.squeeze(-1)
            # 缺失模态 = 完全不确定观点（b=0, u=1），组合后不改变结果
            b_m = torch.where(has[m].unsqueeze(-1), b_m, torch.zeros_like(b_m))
            u_m = torch.where(has[m].unsqueeze(-1), u_m, torch.ones_like(u_m))
            ops.append((b_m, u_m))
        if ds_mode == 'fused_only':                           # 消融：只用融合头
            b, u = b_f, u_f
        else:
            b, u = b_f, u_f
            if ds_mode == 'discounted':
                r_f = torch.sigmoid(self.rel['fuse'](torch.cat([z, z], -1)))
                b, u = discount(b_f, u_f, r_f)
                rel['fuse'] = r_f.squeeze(-1)
            for b_m, u_m in ops:
                b, u = ds_combine(b, u, b_m, u_m)
        alpha = opinion_to_alpha(b, u)
        # 单模态观点之间的冲突度：越高说明各模态"意见不一"，可作为转人工复核的信号
        conflict = torch.zeros(B, device=dev)
        for i in range(len(ops)):
            for j in range(i + 1, len(ops)):
                bi, bj = ops[i][0], ops[j][0]
                conflict = conflict + ((bi.unsqueeze(-1) * bj.unsqueeze(-2)).sum((-1, -2)) - (bi * bj).sum(-1))

        return dict(
            alpha=alpha, prob=alpha / alpha.sum(-1, keepdim=True), uncertainty=u.squeeze(-1),
            alpha_fuse=a_f, alpha_uni=alphas_uni, reliability=rel, conflict=conflict,
            ml_logits=self.ml_head(z), hazard_logits=self.haz_head(z), attr_logits=self.attr_head(z),
            shared=sh, specific=sp, has=has, patch_attn=patch_w, z=z,
        )

    @staticmethod
    def _masked_mean(t, pad):
        keep = (~pad).float().unsqueeze(-1)
        return (t * keep).sum(1) / keep.sum(1).clamp_min(1)


# =============================================================================
# 损失
# =============================================================================
def survival_nll(hazard_logits, time_bin, event):
    """离散时间风险模型。time_bin: 事件/删失发生在第几年（0..T-1）；event: 1=发生，0=删失。
    累计风险 P(T ≤ t) 单调，与 Sybil 的输出形式一致。"""
    h = torch.sigmoid(hazard_logits).clamp(1e-6, 1 - 1e-6)
    T = h.shape[-1]
    t = torch.arange(T, device=h.device).unsqueeze(0)
    before = (t < time_bin.unsqueeze(1)).float()
    at = (t == time_bin.unsqueeze(1)).float()
    ll = (before * torch.log(1 - h)).sum(1) + event * (at * torch.log(h)).sum(1) \
        + (1 - event) * (at * torch.log(1 - h)).sum(1)
    return -ll.mean()


def cumulative_risk(hazard_logits):
    h = torch.sigmoid(hazard_logits)
    return 1 - torch.cumprod(1 - h, -1)


def disentangle_loss(out):
    """共享表示跨模态对齐（只在同时存在的模态对之间）+ 共享/特有正交。"""
    has, sh, sp = out['has'], out['shared'], out['specific']
    align, n = 0., 0
    for a, b in combinations(MODALITIES, 2):
        both = (has[a] & has[b]).float()
        if both.sum() > 0:
            cos = F.cosine_similarity(sh[a], sh[b], -1)
            align = align + ((1 - cos) * both).sum() / both.sum()
            n += 1
    orth = 0.
    for m in MODALITIES:
        hm = has[m].float()
        c = F.cosine_similarity(sh[m], sp[m], -1).pow(2)
        orth = orth + (c * hm).sum() / hm.sum().clamp_min(1)
    return align / max(n, 1) + orth / len(MODALITIES)


def sigmoid_contrastive(za, zb, valid, t=10.0, bias=-10.0):
    """SigLIP 式成对 sigmoid 对比损失（图像-表格共享表示），只用两模态都在的样本。"""
    idx = valid.nonzero().squeeze(-1)
    if idx.numel() < 2:
        return za.sum() * 0
    a, b = F.normalize(za[idx], dim=-1), F.normalize(zb[idx], dim=-1)
    logits = a @ b.t() * t + bias
    lab = 2 * torch.eye(len(idx), device=a.device) - 1
    return -F.logsigmoid(lab * logits).mean()


def total_loss(out, batch, cfg, step, teacher_prob=None):
    losses = {}
    y = batch['y']
    l_cls = edl_loss(out['alpha'], y, step, cfg['edl_anneal_steps']) \
        + 0.5 * edl_loss(out['alpha_fuse'], y, step, cfg['edl_anneal_steps'])
    for m in MODALITIES:                          # 各模态自己的证据头也要监督，否则 DS 组合没有意义
        hm = out['has'][m]
        if hm.any():
            l_cls = l_cls + 0.3 * edl_loss(out['alpha_uni'][m][hm], y[hm], step, cfg['edl_anneal_steps'])
    losses['cls'] = cfg['w_cls'] * l_cls
    if 'y_ml' in batch:
        losses['ml'] = cfg['w_ml'] * F.binary_cross_entropy_with_logits(out['ml_logits'], batch['y_ml'])
    if 'time_bin' in batch:
        losses['surv'] = cfg['w_surv'] * survival_nll(out['hazard_logits'], batch['time_bin'], batch['event'])
    if 'y_attr' in batch:
        losses['attr'] = cfg['w_attr'] * F.binary_cross_entropy_with_logits(out['attr_logits'], batch['y_attr'])
    losses['dis'] = cfg['w_dis'] * disentangle_loss(out)
    losses['con'] = cfg['w_con'] * sigmoid_contrastive(out['shared']['img'], out['shared']['tab'],
                                                      out['has']['img'] & out['has']['tab'])
    if teacher_prob is not None:                  # M10：模态子集向全模态预测蒸馏
        losses['kd'] = cfg['w_kd'] * F.kl_div(out['prob'].clamp_min(1e-8).log(), teacher_prob.detach(),
                                             reduction='batchmean')
    return sum(losses.values()), losses


# =============================================================================
# 训练一步（M10 同时模态丢弃 + M11 闭环）
# =============================================================================
SUBSETS = [  # 图像始终在场（CT 是主模态），枚举辅助模态组合
    {'tab': True, 'txt': True},
    {'tab': True, 'txt': False},
    {'tab': False, 'txt': True},
    {'tab': False, 'txt': False},
]


def train_step(model, bridge, batch_raw, opt, cfg, step, anchor_bridge=None, device='cpu'):
    """batch_raw 需要 ld_vol 列表（每例 (D,H,W) [-1,1]），以及其余字段。
    bridge.train_last=True 且给了 anchor_bridge（冻结的原始 HCT）时进入闭环模式。"""
    batch = prepare_image_inputs(bridge, batch_raw, cfg, device)
    total, logs = 0., {}
    full = model(batch, present=SUBSETS[0])
    loss, parts = total_loss(full, batch, cfg, step)
    total = total + loss
    teacher = full['prob']
    for sub in SUBSETS[1:]:
        out = model(batch, present=sub)
        l, _ = total_loss(out, batch, cfg, step, teacher_prob=teacher)
        total = total + l / (len(SUBSETS) - 1)
    if anchor_bridge is not None and bridge.train_last:
        with torch.no_grad():
            ref = prepare_image_inputs(anchor_bridge, batch_raw, cfg, device, need_unc=False)['den']
        parts['anchor'] = cfg['w_anchor'] * F.l1_loss(batch['den'], ref)
        total = total + parts['anchor']
    opt.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
    opt.step()
    logs.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in parts.items()})
    logs["total"] = float(total.detach())
    return logs


def sample_slices(D, S):
    if D <= S:
        return torch.arange(D)
    return torch.linspace(0, D - 1, S).round().long()


def prepare_image_inputs(bridge, batch_raw, cfg, device, need_unc=True):
    """把一个 batch 整理成模型输入。
    · 在线模式（batch_raw 有 ld_vol）：每例均匀采样切片 → HCT 去噪 + 不确定度。
    · 缓存模式（batch_raw 有 den / unc，来自 CachedCTDataset）：直接使用，不跑 HCT（优化 7）。
    两种模式都补齐到同一切片数，并给出 slice_pad（True = 补齐出来的空切片，注意力里会被屏蔽）。"""
    feats, wins = None, None
    if 'den' in batch_raw:
        if bridge is not None and bridge.train_last:
            raise ValueError("闭环微调（train_last=True）需要在线去噪，不能用缓存")
        dens, uncs = list(batch_raw['den']), list(batch_raw['unc'])
        feats = batch_raw.get('hct_feat')
    else:
        dens, uncs, wins = [], [], []
        S = cfg['max_slices']
        for vol in batch_raw['ld_vol']:
            vol = vol.to(device)
            idx = sample_slices(vol.shape[0], S)
            win = make_25d_windows(vol, bridge.in_ch)[idx]
            den, unc = bridge.forward_windows(win)
            if not need_unc:
                unc = torch.zeros_like(den)
            dens.append(den), uncs.append(unc), wins.append(win if model_needs_25d(cfg) else None)
    S_max = max(d.shape[0] for d in dens)
    pad = lambda t: F.pad(t, [0, 0] * (t.dim() - 1) + [0, S_max - t.shape[0]], mode='constant') \
        if t.shape[0] < S_max else t
    skip = ('ld_vol', 'den', 'unc', 'hct_feat')
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_raw.items() if k not in skip}
    batch['den'] = torch.stack([pad(d.to(device)) for d in dens])
    batch['unc'] = torch.stack([pad(u.to(device)) for u in uncs])
    batch['slice_pad'] = torch.stack([torch.arange(S_max, device=device) >= d.shape[0] for d in dens])
    if feats is not None:
        batch['hct_feat'] = torch.stack([pad(f.to(device)) for f in feats])
    elif wins is not None and wins[0] is not None:
        # HCT 编码器训练时看到的就是 LDCT 的 2.5D 真实相邻切片窗口，这里保持同分布；
        # 去噪结果走并联的多窗位分支。
        batch['ld_25d'] = torch.stack([pad(w) for w in wins])
    return batch


def model_needs_25d(cfg):
    return cfg.get('use_hct_encoder', False)


# =============================================================================
# 文本防泄露（优化 1）
# =============================================================================
# 监督训练 / 推理时允许作为文本输入的来源：都是"做这次 CT 之前就已经有"的信息。
# 当次 CT 的放射报告（current_report）只允许用于阶段 A 的图文对比预训练，不能作为诊断输入，
# 否则模型会直接从报告里的结论读出答案。
TEXT_SOURCES_SUPERVISED = ('chief_complaint', 'history', 'referral', 'prior_report')
TEXT_SOURCES_PRETRAIN = TEXT_SOURCES_SUPERVISED + ('current_report',)

# 原始文本关键词扫描用的默认词表（肺部诊断场景），可按任务替换。命中不一定是泄露（主诉里也可能写"怀疑肿瘤"），
# 但命中率在阳性 / 阴性病例之间差别很大时要人工检查。
LEAK_KEYWORDS = ('恶性', '良性', '腺癌', '鳞癌', '转移', '病理', 'lung-rads', 'malignan', 'benign',
                 'carcinoma', 'adenocarcinoma', 'metasta', 'biopsy', 'pathology')


class TextLeakageError(ValueError):
    pass


def check_text_row(r, stage='supervised'):
    """manifest 一行的文本是否允许使用。要求字段：txt_source；可选 txt_time、ct_time（ISO 日期字符串）。
    stage='supervised'：只允许 TEXT_SOURCES_SUPERVISED，且文本时间必须早于 CT 时间；
    stage='pretrain'  ：额外允许当次报告。"""
    if not r.get('txt_path'):
        return
    src = r.get('txt_source')
    allowed = TEXT_SOURCES_SUPERVISED if stage == 'supervised' else TEXT_SOURCES_PRETRAIN
    if src not in allowed:
        raise TextLeakageError(f"病例 {r.get('id')}：txt_source={src!r} 不允许用于 {stage} 阶段（允许 {allowed}）")
    if stage == 'supervised' and r.get('txt_time') and r.get('ct_time') and str(r['txt_time']) >= str(r['ct_time']):
        raise TextLeakageError(f"病例 {r.get('id')}：文本时间 {r['txt_time']} 不早于 CT 时间 {r['ct_time']}")


def scan_text_leakage(texts, labels, keywords=LEAK_KEYWORDS):
    """在提取 embedding 之前扫描原始文本。返回每个关键词在各类别里的命中率，
    以及最可疑的关键词（各类命中率差距最大的）。texts: list[str]，labels: list[int]。"""
    labels = np.asarray(labels)
    report = {}
    for kw in keywords:
        hit = np.array([kw.lower() in (t or '').lower() for t in texts])
        rates = {int(c): float(hit[labels == c].mean()) for c in np.unique(labels)}
        report[kw] = rates
    gap = {kw: max(v.values()) - min(v.values()) for kw, v in report.items()}
    suspicious = sorted([kw for kw in gap if gap[kw] > 0.1], key=lambda k: -gap[k])
    return dict(rates=report, suspicious=suspicious)


# =============================================================================
# 校准与拒识（优化 3）
# =============================================================================
def dirichlet_temperature(alpha, T):
    """证据缩放：alpha' = 1 + (alpha − 1) / T。T > 1 让模型更保守。"""
    return 1 + (alpha - 1) / T


@torch.no_grad()
def fit_temperature(alpha_val, y_val, grid=None):
    """在验证集上网格搜索使期望概率 NLL 最小的 T。"""
    grid = grid if grid is not None else torch.logspace(-1, 1, 41)
    best, best_T = float('inf'), 1.0
    for T in grid:
        a = dirichlet_temperature(alpha_val, float(T))
        p = a / a.sum(-1, keepdim=True)
        nll = float(-torch.log(p.gather(1, y_val[:, None]).clamp_min(1e-8)).mean())
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


@torch.no_grad()
def expected_calibration_error(prob, y, n_bins=15):
    conf, pred = prob.max(-1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += m.float().mean() * (acc[m].mean() - conf[m].mean()).abs()
    return float(ece)


@torch.no_grad()
def conformal_threshold(prob_cal, y_cal, alpha=0.1):
    """Split conformal（LAC 分数）：在校准集上求阈值 q，使测试时预测集合 {k: p_k ≥ 1 − q}
    以至少 1 − alpha 的概率包含真实类别。"""
    n = len(y_cal)
    scores = 1 - prob_cal.gather(1, y_cal[:, None]).squeeze(1)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(torch.quantile(scores, level))


def conformal_sets(prob, q):
    return prob >= (1 - q)


# =============================================================================
# 数据集（在线去噪 / 离线缓存，优化 7）
# =============================================================================
class MultiModalCTDataset(Dataset):
    """manifest：每行一个病例，字段
        id        病例编号（按病人划分训练 / 验证 / 测试）
        ld_path   低剂量体数据 .npy (D,H,W)，单位 HU（真实 LDCT，或 simulate_ldct 生成）
        y         主诊断类别
        y_ml      多标签，用 ';' 分隔的类别下标（可空）
        time_bin, event   随访（可空）
        num_*     数值临床特征（空 = 缺失），cat_* 类别临床特征（-1 = 缺失）
        txt_path  离线提取的文本 embedding .npy (Lt, text_dim)（可空）
        txt_source / txt_time / ct_time   文本来源与时间（优化 1，txt_path 非空时必填 txt_source）
        dose_*    剂量 / 采集参数（可从 DICOM 的 CTDIvol、Exposure、KVP、SliceThickness 读取）
    数值特征请先在训练集上标准化。stage='supervised' 时会在构造时检查所有文本行。"""

    def __init__(self, rows, num_cols, cat_cols, dose_cols, cfg, stage='supervised'):
        self.rows, self.num_cols, self.cat_cols, self.dose_cols, self.cfg = rows, num_cols, cat_cols, dose_cols, cfg
        for r in rows:
            check_text_row(r, stage)

    def __len__(self):
        return len(self.rows)

    def image_item(self, r):
        lo, hi = self.cfg['hu_range']
        vol = np.load(r['ld_path'], mmap_mode='r').astype(np.float32)
        return dict(ld_vol=torch.from_numpy(np.clip(vol, lo, hi) - lo) / (hi - lo) * 2 - 1)

    def __getitem__(self, i):
        r, cfg = self.rows[i], self.cfg
        num = [r.get(c) for c in self.num_cols]
        cat = [r.get(c, -1) for c in self.cat_cols]
        miss = [v is None or (isinstance(v, float) and math.isnan(v)) for v in num] + [int(c) < 0 for c in cat]
        item = self.image_item(r)
        item.update(
            x_num=torch.tensor([0.0 if m else float(v) for v, m in zip(num, miss)], dtype=torch.float32),
            x_cat=torch.tensor([int(c) for c in cat], dtype=torch.long),
            tab_miss=torch.tensor(miss, dtype=torch.bool),
            has_tab=torch.tensor(not all(miss)),
            dose=torch.tensor([float(r[c]) for c in self.dose_cols], dtype=torch.float32),
            y=torch.tensor(int(r['y'])),
        )
        if r.get('txt_path'):
            item['txt'] = torch.from_numpy(np.load(r['txt_path']).astype(np.float32))
            item['has_txt'] = torch.tensor(True)
        else:
            item['txt'] = torch.zeros(1, cfg['text_dim'])
            item['has_txt'] = torch.tensor(False)
        if r.get('y_ml') is not None:
            ml = torch.zeros(cfg['n_multilabel'])
            for k in str(r['y_ml']).split(';'):
                if k != '':
                    ml[int(k)] = 1
            item['y_ml'] = ml
        if r.get('time_bin') is not None:
            item['time_bin'] = torch.tensor(int(r['time_bin']))
            item['event'] = torch.tensor(float(r['event']))
        return item


@torch.no_grad()
def cache_hct_outputs(bridge, rows, cfg, out_dir, img_branch=None, device='cpu', tag='hct'):
    """优化 7：HCT 冻结时（阶段 A、B），把每例的去噪结果、不确定度（以及可选的 HCT 编码器特征）
    预先算好存成 .npz（float16），训练时不再每步跑 HCT 与集成 / 误差头。
    img_branch：传入 use_hct=True 的 ImageBranch 时一并缓存 RRDB 编码器特征（体积约为去噪图的 3–5 倍）。
    会在每行写入 cache_path，并在 out_dir 写 meta.json 记录缓存条件；HCT 权重、unc_mode 或 max_slices
    改变后必须重新缓存。"""
    import json
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = cfg['hu_range']
    bridge.eval()
    for r in rows:
        vol = np.load(r['ld_path'], mmap_mode='r').astype(np.float32)
        vol = (torch.from_numpy(np.clip(vol, lo, hi) - lo) / (hi - lo) * 2 - 1).to(device)
        idx = sample_slices(vol.shape[0], cfg['max_slices'])
        win = make_25d_windows(vol, bridge.in_ch)[idx]
        den, unc = bridge.forward_windows(win)
        out = dict(den=den.cpu().half().numpy(), unc=unc.cpu().half().numpy(), idx=idx.numpy())
        if img_branch is not None and img_branch.use_hct:
            out['hct_feat'] = torch.cat([img_branch.enc.encode(win[i:i + 8]) for i in range(0, len(win), 8)]
                                        ).cpu().half().numpy()
        path = os.path.join(out_dir, f"{r['id']}.npz")
        np.savez(path, **out)
        r['cache_path'] = path
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(dict(tag=tag, unc_mode=bridge.unc_mode, unc_ref=bridge.unc_ref, max_slices=cfg['max_slices'],
                       hu_range=list(cfg['hu_range']), n_extras=len(bridge.extras), n_tta=bridge.n_tta,
                       has_feat=img_branch is not None and img_branch.use_hct), f, ensure_ascii=False, indent=1)
    return rows


class CachedCTDataset(MultiModalCTDataset):
    """读取 cache_hct_outputs 的结果。没有缓存编码器特征时做随机翻转 / 旋转增强
    （去噪图与不确定度同步变换）；有特征时不做空间增强，因为卷积特征对翻转只近似等变。"""

    def __init__(self, *a, augment=True, **k):
        super().__init__(*a, **k)
        self.augment = augment

    def image_item(self, r):
        z = np.load(r['cache_path'])
        den = torch.from_numpy(z['den'].astype(np.float32))
        unc = torch.from_numpy(z['unc'].astype(np.float32))
        item = dict(den=den, unc=unc)
        if 'hct_feat' in z.files:
            item['hct_feat'] = torch.from_numpy(z['hct_feat'].astype(np.float32))
        elif self.augment:
            k = np.random.randint(4)
            flip = np.random.rand() < 0.5
            for key in ('den', 'unc'):
                t = torch.rot90(item[key], k, [-2, -1])
                item[key] = torch.flip(t, [-1]) if flip else t
        return item


def collate(items):
    out = {}
    for key in ('ld_vol', 'den', 'unc', 'hct_feat'):          # 每例切片数可能不同，保留为列表
        if key in items[0]:
            out[key] = [it[key] for it in items]
    Lt = max(it['txt'].shape[0] for it in items)
    out['txt'] = torch.stack([F.pad(it['txt'], [0, 0, 0, Lt - it['txt'].shape[0]]) for it in items])
    out['txt_mask'] = torch.stack([torch.arange(Lt) >= it['txt'].shape[0] for it in items])
    for k in items[0]:
        if k in out or k == 'txt':
            continue
        out[k] = torch.stack([it[k] for it in items])
    return out


# =============================================================================
# 冒烟测试
# =============================================================================
def smoke(hct_path=None):
    import copy
    import tempfile
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = dict(CFG, dim=64, heads=4, slice_depth=1, fuse_depth=2, tab_depth=1, max_slices=6, text_dim=32)
    B, D, H, W = 3, 10, 128, 128
    n_num, cat_cards = 5, [2, 3]
    C = cfg['hct_in_ch']

    hct_enc, enc_dim = None, None
    if hct_path:
        h = load_hct_module(hct_path)
        den_net = h.LDCTDenoiserV6(in_ch=C, bc=16, growth=8, bot_heads=2, dec_depths=(1, 1, 1, 1))
        hct_enc, enc_dim = den_net.encoder, 16 * 8
        cfg['use_hct_encoder'] = True
        print('[smoke] 使用真实 HCT 结构（缩小版）')
    else:
        den_net = TinyDenoiser(C)
        with torch.no_grad():                                  # 让替身去噪器有一点真实的平滑作用
            den_net.head.weight.normal_(0, 1e-3)
    # 快照集成：用加了小扰动的副本模拟 EMA / SWA / best 等不同权重
    extras = []
    for k in range(2):
        e = copy.deepcopy(den_net)
        with torch.no_grad():
            for p in e.parameters():
                p.add_(torch.randn_like(p) * 1e-3)
        extras.append(e)

    # ---- 优化 2：误差头在配对数据上训练 + 评估 ----
    def synth_pairs(n, bs=4, ps=64, seed=0):
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(n):
            nd = F.avg_pool2d(torch.rand(bs, 1, ps, ps, generator=g) * 2 - 1, 5, 1, 2)
            sigma = torch.rand(bs, 1, 1, 1, generator=g) * 0.08 + 0.01      # 不同剂量 → 不同噪声
            ld = nd.repeat(1, C, 1, 1) + sigma * torch.randn(bs, C, ps, ps, generator=g)
            out.append((ld, nd))
        return out
    # 误差头本身的验证用一个"相邻切片取平均"的简单去噪器：它的误差随噪声水平变化，误差头应能学出这种关系
    mean_den = nn.Conv2d(C, 1, 1, bias=False)
    nn.init.constant_(mean_den.weight, 1.0 / C)
    pre = HCTBridge(mean_den, C, n_tta=1, unc_mode='tta_residual')
    err_head = DenoiseErrorHead(C, width=8)
    torch.manual_seed(0)
    hist = train_error_head(pre, err_head, synth_pairs(40), steps=150, lr=2e-3, log_every=0)
    ev = eval_error_head(pre, err_head, synth_pairs(6, seed=1), cfg['hu_range'])
    print(f"[smoke] 误差头：Laplace NLL {hist[0]:.3f} → {hist[-1]:.3f}；"
          f"块级 Spearman(预测, 真实误差) = {ev['spearman']:.3f}")
    print('[smoke] 误差头校准（预测 HU, 真实 HU, 块数）前三组:',
          [tuple(round(v, 1) if isinstance(v, float) else v for v in row) for row in ev['calib'][:3]])

    bridge = HCTBridge(den_net, C, extra_denoisers=extras, n_tta=1, err_head=err_head,
                       unc_mode='error_head', unc_ref_hu=cfg['unc_ref_hu'], train_last=True)
    anchor = HCTBridge(copy.deepcopy(den_net), C, n_tta=1, unc_mode='tta_residual')

    model = HCTMMDx(cfg, n_num, cat_cards, n_dose=3, hct_encoder=hct_enc, hct_enc_dim=enc_dim)
    params = [p for p in list(model.parameters()) + list(bridge.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.05)
    n_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[smoke] 可训练参数（诊断模型）: {n_model / 1e6:.2f} M')

    tab_miss = torch.zeros(B, n_num + len(cat_cards), dtype=torch.bool)
    tab_miss[1, :3] = True                                     # 部分缺失
    tab_miss[2] = True                                         # 整个表格缺失
    batch_raw = dict(
        ld_vol=[torch.rand(D + i, H, W) * 2 - 1 for i in range(B)],
        x_num=torch.randn(B, n_num), x_cat=torch.tensor([[0, 1], [1, 2], [0, 0]]), tab_miss=tab_miss,
        has_tab=torch.tensor([True, True, False]),
        txt=torch.randn(B, 7, cfg['text_dim']), txt_mask=torch.zeros(B, 7, dtype=torch.bool),
        has_txt=torch.tensor([True, False, True]),
        dose=torch.tensor([[0.25, 1.2, 1.0], [0.1, 1.0, 1.0], [1.0, 1.2, 3.0]]),
        y=torch.tensor([0, 2, 1]), y_ml=torch.randint(0, 2, (B, cfg['n_multilabel'])).float(),
        time_bin=torch.tensor([2, 5, 0]), event=torch.tensor([1., 0., 1.]),
        y_attr=torch.randint(0, 2, (B, cfg['n_attr'])).float(),
    )
    batch_raw['txt_mask'][0, 5:] = True

    print('[smoke] —— 在线去噪 + 闭环微调 ——')
    for step in range(2):
        logs = train_step(model, bridge, batch_raw, opt, cfg, step, anchor_bridge=anchor)
        print(f'[smoke] step {step}: ' + ', '.join(f'{k}={v:.4f}' for k, v in logs.items()))

    model.eval()
    with torch.no_grad():
        batch = prepare_image_inputs(bridge, batch_raw, cfg, 'cpu')
        out = model(batch)
        out_img = model(batch, present={'tab': False, 'txt': False})
        out_notab = model(batch, present={'tab': False})
    print('[smoke] 不确定度 u（单位 20 HU）均值:', round(float(batch['unc'].mean()), 3),
          ' 补齐切片数:', batch['slice_pad'].sum(1).tolist())
    print('[smoke] 概率:', out['prob'].numpy().round(3).tolist())
    print('[smoke] 证据不确定度 全模态:', out['uncertainty'].numpy().round(3).tolist(),
          ' 仅图像:', out_img['uncertainty'].numpy().round(3).tolist())
    print('[smoke] 可靠性折扣:', {k: v.numpy().round(2).tolist() for k, v in out['reliability'].items()},
          ' 模态冲突度:', out['conflict'].numpy().round(3).tolist())
    assert torch.isfinite(out['prob']).all()
    assert torch.allclose(out['prob'].sum(-1), torch.ones(B), atol=1e-5)
    d = float((out_notab['prob'][2] - out['prob'][2]).abs().max())
    print('[smoke] 样本 2 表格本就缺失，关掉表格前后概率差:', d)
    assert d < 1e-5

    # ---- 优化 3：校准与 conformal ----
    g = torch.Generator().manual_seed(2)
    a_val = 1 + torch.rand(200, 3, generator=g) * 20
    y_val = torch.randint(0, 3, (200,), generator=g)
    T = fit_temperature(a_val, y_val)
    p0 = a_val / a_val.sum(-1, keepdim=True)
    aT = dirichlet_temperature(a_val, T)
    pT = aT / aT.sum(-1, keepdim=True)
    q = conformal_threshold(pT, y_val, alpha=0.1)
    cover = float(conformal_sets(pT, q)[torch.arange(200), y_val].float().mean())
    print(f'[smoke] 温度 T={T:.2f}，ECE {expected_calibration_error(p0, y_val):.3f} → '
          f'{expected_calibration_error(pT, y_val):.3f}；conformal 覆盖率 {cover:.2f}（目标 ≥ 0.90）')

    # ---- 优化 1：文本防泄露 ----
    try:
        check_text_row({'id': 'demo', 'txt_path': 'x.npy', 'txt_source': 'current_report'}, 'supervised')
        raise AssertionError('应当拦截当次报告')
    except TextLeakageError as e:
        print('[smoke] 已拦截:', e)
    check_text_row({'id': 'demo', 'txt_path': 'x.npy', 'txt_source': 'current_report'}, 'pretrain')
    scan = scan_text_leakage(['咳嗽两周', '病理提示腺癌', '体检发现结节', '术后病理：恶性'], [0, 1, 0, 1])
    print('[smoke] 关键词扫描可疑词:', scan['suspicious'])

    # ---- 优化 7：离线缓存 → CachedCTDataset → 训练 ----
    print('[smoke] —— 离线缓存模式 ——')
    bridge.set_train_last(False)
    tmp = tempfile.mkdtemp(prefix='mmdx_smoke_')
    rows = []
    for i in range(B):
        p = os.path.join(tmp, f'ld_{i}.npy')
        np.save(p, (np.random.rand(D + i, H, W) * 1500 - 1000).astype(np.float32))
        rows.append(dict(id=f'case{i}', ld_path=p, y=i % 3, num_a=0.1 * i, num_b=None, cat_a=i % 2,
                         dose_a=0.25, dose_b=1.2, txt_path=None))
    tp = os.path.join(tmp, 'txt0.npy')
    np.save(tp, np.random.randn(4, cfg['text_dim']).astype(np.float32))
    rows[0].update(txt_path=tp, txt_source='history', txt_time='2024-01-01', ct_time='2024-02-01')
    cache_hct_outputs(bridge, rows, cfg, os.path.join(tmp, 'cache'), img_branch=model.img)
    model2 = HCTMMDx(cfg, 2, [2], n_dose=2, hct_encoder=hct_enc, hct_enc_dim=enc_dim)
    ds = CachedCTDataset(rows, ['num_a', 'num_b'], ['cat_a'], ['dose_a', 'dose_b'], cfg)
    cb = collate([ds[i] for i in range(B)])
    opt2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=1e-4)
    logs = train_step(model2, None, cb, opt2, cfg, 0)
    print('[smoke] 缓存模式 step 0: ' + ', '.join(f'{k}={v:.4f}' for k, v in logs.items()))
    print('[smoke] 缓存文件:', sorted(os.listdir(os.path.join(tmp, 'cache'))))
    print('[smoke] OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--with-hct', default=None, help='hct_final.py 的路径')
    a = ap.parse_args()
    if a.smoke:
        smoke(a.with_hct)
    else:
        print(__doc__)
