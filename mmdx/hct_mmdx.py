"""
HCT-MMDx：去噪置信度引导的低剂量 CT 多模态病情诊断模型（第二阶段）
==========================================================================
第一阶段：HCT-UNet（hct_final.py 里的 LDCTDenoiserV6）把 LDCT 去噪成接近 NDCT 的图像。
第二阶段（本文件）：以去噪后的 CT 为主模态，联合临床表格、文本（报告/主诉）、扫描剂量信息判断病情。

设计要点（每一条后面括号里是主要参考的文献，编号对应《文献综述与设计说明》）
  M1 去噪置信度引导注意力 DCGA：用 HCT 的 8 变换 TTA 方差 + 残差 |LD - 去噪| 估计每个像素的去噪不确定度，
     在 token 池化时作为注意力偏置，压低"可能被去噪抹掉/编造"区域的权重。           （创新点 C1；动机来自 [17]）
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


class HCTBridge(nn.Module):
    """包装训练好的 LDCTDenoiserV6。

    forward(ld_vol) 输入 (D, H, W)，[-1,1] 归一化的 LDCT 体数据，输出：
      den : (D, H, W) 去噪结果
      unc : (D, H, W) 去噪不确定度 = TTA 标准差 + β·|LD - den|（归一化到每例的 99 分位）
    train_last=True 时只放开解码末端 dec1 + head 的梯度（M11 闭环微调），其余冻结。
    """

    def __init__(self, denoiser, in_ch=5, n_tta=8, beta=0.5, train_last=False):
        super().__init__()
        self.net = denoiser
        self.in_ch = in_ch
        self.n_tta = n_tta
        self.beta = beta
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

    def _run(self, x, chunk=8):
        outs = []
        for i in range(0, x.shape[0], chunk):
            outs.append(self.net(x[i:i + chunk]))
        return torch.cat(outs, 0)

    def forward(self, ld_vol, slice_idx=None):
        win = make_25d_windows(ld_vol, self.in_ch)
        if slice_idx is not None:
            win = win[slice_idx]
        center = win[:, self.in_ch // 2]
        grad_ok = self.train_last and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad_ok):
            den = self._run(win).squeeze(1)            # 主输出（可带梯度）
        with torch.no_grad():                          # 不确定度只作为置信度，不回传梯度
            preds = [den.detach()]
            for fwd, inv in TTA[1:self.n_tta]:
                preds.append(inv(self._run(fwd(win))).squeeze(1))
            preds = torch.stack(preds, 0)
            std = preds.std(0) if len(preds) > 1 else torch.zeros_like(den)
            unc = std + self.beta * (center - den.detach()).abs()
            q = torch.quantile(unc.flatten().float()[::max(1, unc.numel() // 100000)], 0.99).clamp_min(1e-6)
            unc = (unc / q).clamp(0, 3)
        return den.clamp(-1, 1), unc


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

    def forward(self, ld_25d, win_unc):
        _, bot = self.rrdb(ld_25d)
        return self.proj(bot) + self.win(win_unc)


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

    def forward(self, den, unc, ld_25d=None, film=None):
        """den/unc: (B, S, H, W)；ld_25d: (B, S, C, H, W)（use_hct 时需要）；
        film: (gamma, beta) 各 (B, d)，来自 HyperFiLM。
        返回 tokens (B, 1+S, d)，以及 patch / slice 注意力（可解释性）。"""
        B, S, H, W = den.shape
        win = multi_window(den.reshape(B * S, H, W), self.cfg['hu_range'], self.cfg['windows'])
        x = torch.cat([win, unc.reshape(B * S, 1, H, W)], 1)
        f = self.enc(ld_25d.flatten(0, 1), x) if self.use_hct else self.enc(x)   # (B*S, d, h, w)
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
        for blk in self.slice_blocks:
            x = blk(x, attn_bias=bias)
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
        # M8 证据头：每个模态（特有 + 共享）一个，融合一个
        self.ev_uni = nn.ModuleDict({m: nn.Linear(2 * d, K) for m in MODALITIES})
        self.ev_fuse = nn.Linear(d, K)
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
        img_tok, patch_w = self.img(batch['den'], batch['unc'], batch.get('ld_25d'), film=self.film(cond))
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

        # ---- M8 证据融合 ----
        b_f, u_f, a_f = evidence_to_opinion(F.softplus(self.ev_fuse(z)))
        b, u = b_f, u_f
        alphas_uni = {}
        for m in MODALITIES:
            _, _, a_m = evidence_to_opinion(F.softplus(self.ev_uni[m](torch.cat([sp[m], sh_fill[m]], -1))))
            alphas_uni[m] = a_m
            b_m, u_m, _ = evidence_to_opinion(a_m - 1)
            # 缺失模态 = 完全不确定观点（b=0, u=1），组合后不改变结果
            b_m = torch.where(has[m].unsqueeze(-1), b_m, torch.zeros_like(b_m))
            u_m = torch.where(has[m].unsqueeze(-1), u_m, torch.ones_like(u_m))
            b, u = ds_combine(b, u, b_m, u_m)
        alpha = opinion_to_alpha(b, u)

        return dict(
            alpha=alpha, prob=alpha / alpha.sum(-1, keepdim=True), uncertainty=u.squeeze(-1),
            alpha_fuse=a_f, alpha_uni=alphas_uni,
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
    """对每例 LDCT 体数据：均匀采样切片 → HCT 去噪 + 不确定度 → 补齐到同一切片数。"""
    dens, uncs, wins = [], [], []
    S = cfg['max_slices']
    for vol in batch_raw['ld_vol']:
        vol = vol.to(device)
        idx = sample_slices(vol.shape[0], S)
        den, unc = bridge(vol, idx)
        if not need_unc:
            unc = torch.zeros_like(den)
        win = make_25d_windows(vol, bridge.in_ch)[idx] if model_needs_25d(cfg) else None
        dens.append(den), uncs.append(unc), wins.append(win)
    S_max = max(d.shape[0] for d in dens)
    pad = lambda t: F.pad(t, [0, 0] * (t.dim() - 1) + [0, S_max - t.shape[0]], mode='constant') \
        if t.shape[0] < S_max else t
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_raw.items() if k != 'ld_vol'}
    batch['den'] = torch.stack([pad(d) for d in dens])
    batch['unc'] = torch.stack([pad(u) for u in uncs])
    if wins[0] is not None:
        # HCT 编码器训练时看到的就是 LDCT 的 2.5D 真实相邻切片窗口，这里保持同分布；
        # 去噪结果走并联的多窗位分支。
        batch['ld_25d'] = torch.stack([pad(w) for w in wins])
    return batch


def model_needs_25d(cfg):
    return cfg.get('use_hct_encoder', False)


# =============================================================================
# 数据集骨架
# =============================================================================
class MultiModalCTDataset(Dataset):
    """manifest：每行一个病例，字段
        ld_path   低剂量体数据 .npy (D,H,W)，单位 HU（真实 LDCT，或 simulate_ldct 生成）
        y         主诊断类别
        y_ml      多标签，用 ';' 分隔的类别下标（可空）
        time_bin, event   随访（可空）
        num_*     数值临床特征（空 = 缺失），cat_* 类别临床特征（-1 = 缺失）
        txt_path  离线提取的文本 embedding .npy (Lt, text_dim)（可空）
        dose_*    剂量 / 采集参数
    数值特征请先在训练集上标准化。"""

    def __init__(self, rows, num_cols, cat_cols, dose_cols, cfg):
        self.rows, self.num_cols, self.cat_cols, self.dose_cols, self.cfg = rows, num_cols, cat_cols, dose_cols, cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r, cfg = self.rows[i], self.cfg
        lo, hi = cfg['hu_range']
        vol = np.load(r['ld_path'], mmap_mode='r').astype(np.float32)
        vol = torch.from_numpy(np.clip(vol, lo, hi) - lo) / (hi - lo) * 2 - 1
        num = [r.get(c) for c in self.num_cols]
        cat = [r.get(c, -1) for c in self.cat_cols]
        miss = [v is None or (isinstance(v, float) and math.isnan(v)) for v in num] + [int(c) < 0 for c in cat]
        item = dict(
            ld_vol=vol,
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


def collate(items):
    out = {'ld_vol': [it['ld_vol'] for it in items]}
    Lt = max(it['txt'].shape[0] for it in items)
    out['txt'] = torch.stack([F.pad(it['txt'], [0, 0, 0, Lt - it['txt'].shape[0]]) for it in items])
    out['txt_mask'] = torch.stack([torch.arange(Lt) >= it['txt'].shape[0] for it in items])
    for k in items[0]:
        if k in ('ld_vol', 'txt'):
            continue
        out[k] = torch.stack([it[k] for it in items])
    return out


# =============================================================================
# 冒烟测试
# =============================================================================
def smoke(hct_path=None):
    torch.manual_seed(0)
    cfg = dict(CFG, dim=64, heads=4, slice_depth=1, fuse_depth=2, tab_depth=1, max_slices=6, text_dim=32)
    B, D, H, W = 3, 10, 128, 128
    n_num, cat_cards = 5, [2, 3]

    hct_enc, enc_dim = None, None
    if hct_path:
        h = load_hct_module(hct_path)
        den_net = h.LDCTDenoiserV6(in_ch=cfg['hct_in_ch'], bc=16, growth=8, bot_heads=2, dec_depths=(1, 1, 1, 1))
        hct_enc, enc_dim = den_net.encoder, 16 * 8
        cfg['use_hct_encoder'] = True
        print('[smoke] 使用真实 HCT 结构（缩小版）')
    else:
        den_net = TinyDenoiser(cfg['hct_in_ch'])
    bridge = HCTBridge(den_net, cfg['hct_in_ch'], n_tta=4, train_last=True)
    import copy
    anchor = HCTBridge(copy.deepcopy(den_net), cfg['hct_in_ch'], n_tta=1)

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

    for step in range(3):
        logs = train_step(model, bridge, batch_raw, opt, cfg, step, anchor_bridge=anchor)
        print(f'[smoke] step {step}: ' + ', '.join(f'{k}={v:.4f}' for k, v in logs.items()))

    model.eval()
    with torch.no_grad():
        batch = prepare_image_inputs(bridge, batch_raw, cfg, 'cpu')
        out = model(batch)
        out_img = model(batch, present={'tab': False, 'txt': False})
    print('[smoke] 概率:', out['prob'].numpy().round(3))
    print('[smoke] 不确定度（全模态）:', out['uncertainty'].numpy().round(3),
          ' 仅图像:', out_img['uncertainty'].numpy().round(3))
    print('[smoke] 累计风险(年):', cumulative_risk(out['hazard_logits']).numpy().round(3)[0])
    print('[smoke] patch 注意力形状:', tuple(out['patch_attn'].shape))
    assert torch.isfinite(out['prob']).all()
    assert torch.allclose(out['prob'].sum(-1), torch.ones(B), atol=1e-5)
    # 缺失模态不应改变"把它当缺失"的结果：样本 2 没有表格，关掉表格前后应一致
    out_notab = model(batch, present={'tab': False})
    print('[smoke] 样本 2 表格本就缺失，关掉表格前后概率差:',
          float((out_notab['prob'][2] - out['prob'][2]).abs().max()))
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
