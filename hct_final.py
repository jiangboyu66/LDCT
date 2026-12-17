"""
    Transformer-Based Attention Framework for
    Noise Reduction and Detail Preservation in Low-Dose CT Imaging — 最终训练版（基于 V6 / temp.py）
    ==========================================================================
    最终版相对 temp.py（V6）的改动
      F1 损失方案定稿（目标指标 PSNR / SSIM / RMSE）：
           主训练  L = 1.0·Charbonnier + 0.5·SSIM(与评估一致的 skimage 实现)
           fine-tune  L = MSE（纯 MSE，不加 Charbonnier）
         理由：PSNR 与 RMSE 都只是 MSE 的单调函数，MSE 的最优解就是这两个指标的最优解；
         SSIM 项直接对齐 SSIM 指标，并且在主训练阶段提供结构 / 细节梯度。
         不使用 Perceptual / FFT 幅度谱 / Sobel 幅值 / 噪声加权 L1：前三项奖励"纹理能量与 NDCT 一致"，
         而 NDCT 自身带有不可预测的噪声，模型去拟合这部分纹理会抬高 MSE；噪声加权 L1 改变了像素权重，
         与 PSNR 的等权平均不一致。这些项仍可通过 --set 打开做消融。
         可选的细节项：Haar 小波 L1（lw）是对残差的线性变换，不会诱导模型生成伪纹理，是唯一推荐
         的候选细节项。默认关闭；只有消融显示 PSNR 基本不掉（< 0.05 dB）且细节确有改善时才打开：
           python hct_final.py --epoch-scale 0.375 --tag abl_wav --set loss_main.lw=0.05
      F2 评估新增 RMSE（HU）：逐切片 RMSE = sqrt(MSE)，结果文件、逐切片 CSV、汇总、5 折汇总都会写出。
      F3 默认 run_tag='final'，与 V6 的运行目录分开。

    以下为 V6 相对 V5 的改动说明（保持不变）。
    ==========================================================================
    相对 V5 的改动。每一项都能在 CFG 里单独改回 V5 的取值，方便做消融实验
    （V5 对应的取值见下方 V5_COMPAT）。

    结构
      A1 skip_fuse       decoder 每一级把 encoder 特征逐像素加回主干（零初始化）。
                         V5 的 skip 只经过 CSAS 的 8×8 池化，高分辨率细节到不了 decoder。
      A2 fix_shift_mask  修复 shifted-window 注意力 mask：V5 把布尔值 shift>0 当作位移量
                         （-True == -1），并且先 roll 后 pad。V6 先 pad 再 roll、传整数位移。
      A3 abs_pos=False   去掉瓶颈层的绝对位置编码（随机裁剪下没有语义，还要随尺寸插值）。
      A4 csas_pool       CSAS 的 kv 池化从"固定 8×8 网格"改为"固定物理尺寸"（每个 token 32×32 像素）。
      A5 csg_mode        CSG 改为残差形式；通道注意力改用局部池化，不再用整图均值。
      A6 norm='ln'       encoder 的 GroupNorm（growth=32 时就是 InstanceNorm）换成逐像素 LayerNorm2d。
      A7 pre_norm_block  DualScaleBlock 去掉末尾的 LayerNorm（默认关闭，可作为消融项）。

    损失
      L1 默认去掉与 PSNR 原理冲突的项：Perceptual / FFT 幅度谱 / Sobel 梯度幅值
         （权重为 0 时不构造对应模块，也不再下载 ResNet50）。
      L2 SSIM 损失与评估完全一致（skimage 默认：7×7 均匀窗、单尺度、样本协方差、HU 亮度）。
      L3 fine-tune 阶段去掉 Charbonnier（V5 中 lc=0.05 时 L1 梯度大于 MSE 梯度）。
      L4 感知损失（默认关闭，lp > 0 时启用）的改法：
         P1 送入 ResNet50 前先按软组织窗 [-160, 240] HU 映射（V5 用全 HU 范围，软组织只占 16%）；
         P2 各层特征沿通道单位化后再比较（LPIPS 做法），各层贡献可比；
         P3 只计算到所需的最深一层（V5 每次都把 layer4 / fc 也算一遍）；
         P4 权重始终冻结、BN 始终为 eval 模式（外部调用 .train() 也不会改变）；
         P5 训练日志每轮打印感知项占总损失的比例和当前 lp；
         P6 lp 自动校准：每个阶段开始时用当前模型测量各损失项，定出初始 lp；之后每轮按上一轮的
            均值重新计算，使感知项约占总损失的 perc_share（默认 10%）。lp 写入断点，续训时保持一致。
      另附工具：--loss-shares 从 V5 的 checkpoint（精确）或训练日志（近似）算出各损失项的占比。

    训练 / 评估
      T1 切片文件按自然排序；LD/ND 优先按文件名配对，否则要求数量一致（不再静默截断）。
      T2 固定随机种子；训练读取用 mmap 只读裁剪区域。
      T3 训练 patch 至少含 30% 身体区域；z 方向翻转增强；2.5D 窗口默认 5 张切片。
      T4 fine-tune 阶段每 10 轮存一次 EMA 快照，SWA 对最后 6 个快照求平均。
      T5 最终模型（EMA / raw / SWA / best）只在验证集上选择，测试集只评估选中的那一个。
      T6 所有验证（训练中的验证、最终在验证集上选模型）都不做 TTA；只有最终的测试集评估用 TTA。
         训练中的验证用整图推理 + AMP + 验证集隔片采样。
      T7 每 10 轮写一次 last.pth（原子写入）；配置不一致时拒绝续训；显存不足时 batch 自动降为 3/4。
      T9 batch 默认适配 A100 80GB（batch_sizes），并用梯度累积保持 V5 的等效 batch（grad_accum）。
         12GB 显卡用 --set "batch_sizes={128:8,192:2,256:2,320:1}"。
      T8 逐切片结果带患者 ID，汇总里给出逐患者指标。
      S1 默认固定一次患者级划分，7 人训练 / 2 人验证 / 1 人测试
         （test_patients / val_patients，其余患者自动作为训练集）。
         注意：V5 是 6/2/2 的 5 折，换划分后 V6 与 V5 的数值不能直接比较。
      CV1 --cv：5 折交叉验证。测试患者固定（test_patients，默认 L506），不参与任何一折的训练和选模型；
          其余 9 人按 cv_folds 轮流做验证集，每折 2 人验证、7 人训练。9 人分 5 折、每折 2 人，
          有 1 人要验证两次：默认 L067 在第 1 折和第 5 折各一次（第 1 折与单次划分 v6 相同）。
          每折是一个独立的运行（{tag}_fold1 … {tag}_fold5），各自续训、各自在本折验证集上选模型，
          再在同一个测试患者上评估；最后汇总各折测试指标的 Mean ± Std（{tag}_cv_summary.txt / .json / .csv）。
          --fold 只跑指定的折（多张卡时每张卡跑一折）；--cv-summary 只汇总已完成的折。
      T10 学习率曲线：开训时打印关键轮次的学习率，并画出完整计划曲线 lr_curve.png；训练中每次存档
          把实际学习率叠加上去（主训练 + fine-tune，线性 / 对数两种纵轴）。training_curves.png 也随存档更新。
      T11 lr_p1_ramp：patch 128→192 时学习率也先爬升 r 轮（6e-6 → 6e-5）再余弦下降，与后两次切换一致。
          V5 在这里从 6e-7 一步跳到 6e-5（约 100 倍），容易出现 loss 尖峰。
      T12 ft_sched='swa_cycles'：fine-tune 改为等长余弦周期（周期 = swa_every，默认 10 轮），
          每个周期最后一轮降到 ft_eta_min；周期从训练末尾往前排，最后一轮一定是周期末（最低学习率）。
          SWA 快照取在每个周期末（Izmailov et al. 2018 的循环学习率 SWA 做法）。
          V5 用 CosineAnnealingWarmRestarts(T_0=20, T_mult=2)：周期 20/40/80 轮，100 轮的 fine-tune
          结束在第三个周期中间（学习率 2.65e-6），SWA 快照也落在周期中学习率较高的位置。
      T13 进度表可配置：max_patch=256 不训练 320（256 一直训练到主训练结束）；main_epochs / ft_epochs
          设定主训练 / fine-tune 的轮数。默认值（320 / 300 / 100）与 V5 相同，旧的断点可以直接续训。
          每轮对每张训练切片裁一个 patch，计算量与 patch 面积成正比：V5 的 320 阶段（151–300 轮）
          按像素量约占整个训练的一半，而这一段的学习率最高只有 1e-5。
      T14 init_from：从已有运行的 checkpoint（运行目录 / last.pth / best.pth / swa.pth）直接进入
          fine-tune，跳过主训练。权重先复制到 {run_dir}/init.pth，续训只读这份副本；会检查网络结构一致、
          验证 / 测试患者没有出现在原运行的训练集里。最终选模型时，初始权重本身（init）也作为候选。
      T15 每轮打印训练用时和预计剩余时间（按 patch 面积换算，不含验证）。
      C1 --ceiling：不训练、不需要 GPU，计算当前评估方式下的理论上限。Mayo 的 1/4 剂量图像是在全剂量
          投影数据上插入噪声得到的：LD = FD + 独立噪声，噪声方差约为 FD 自身噪声的 3 倍。参考图 FD 本身
          带噪声，即使已知真实无噪图像，对 FD 的最优估计的 MSE 也只能降到 LDCT 输入的 1/4，
          所以 PSNR 上限 ≈ LDCT 输入的 PSNR + 6.02 dB。另给出 SSIM 上限的估计值，以及 LDCT 输入在
          其他常见评估方式（[-1024,3072]/4096、[-160,240]/400）下的指标，用来和论文表格里的 LDCT 行对照。
      E1 hu_range：网络输入 / 输出的 HU 截断范围（默认 [-1000, 1500] = V5）。网络只能输出这个范围内的值，
          要按 [-1024, 3072] / 4096 的方式评估，就要用 hu_range=(-1024, 3072) 从头训练。
      E2 eval_range：评估指标的 HU 截断范围，data_range = hi - lo（默认与 hu_range 相同）。与 hu_range 不同时，
          参考图直接读原始 FD，不经过 hu_range 截断。结果文件里都写明了评估方式。
      E3 --evaluate：不训练，按指定的评估方式重新评估一个已有运行的模型（网络结构、hu_range、患者划分
          都取自该运行的配置记录）。
      E4 两个原本按归一化单位定义的量改为按 HU 固定，换 hu_range 时含义不变：
         · aug_intensity 的 ±5% 缩放以 250 HU 为中心（V5：[-1, 1] 的中点，hu_range 默认时就是 250 HU）。
           之前以归一化区间的中点为中心，hu_range=(-1024, 3072) 时中心变成 1024 HU，
           软组织的偏移从 ±12.5 HU 变成 ±51 HU，是 V5 的 4 倍。
         · Charbonnier 的 eps = 1.25 HU（V5：归一化单位下的 1e-3）。
         hu_range 为默认的 [-1000, 1500] 时与之前逐位一致，旧断点照常续训；E4 之前开始的其他 hu_range
         运行会被拒绝续训（训练方式变了），需要换 tag 或删除旧运行目录。
      epoch_scale：所有 epoch 边界按比例缩放，用于快速消融（例如 0.375 → 共 150 轮）。

    用法
      python hct_final.py                                                   # 完整训练（7/2/1 划分）
      python hct_final.py --epoch-scale 0.375 --tag abl_base                # 快速消融：基线
      python hct_final.py --epoch-scale 0.375 --tag abl_noskip --set skip_fuse=False
      python hct_final.py --set loss_main.ls=0.3 --tag v6_ls03              # 嵌套项用点号
      python hct_final.py --epoch-scale 0.375 --tag abl_perc --set loss_main.lp=0.05   # 开启感知损失
      python hct_final.py --tag v6_t333 --set "test_patients=['L333']" --set "val_patients=['L067','L096']"
                                                                          # 换测试 / 验证患者（必须换 tag）
      python hct_final.py --tag v6_fast --set max_patch=256 --set main_epochs=200   # 不训练 320，主训练 200 轮
      python hct_final.py --tag v6_ft --set init_from=/home/user/joshua82/LDCT_Project/output/checkpoints/v6/last.pth
                                                                          # 从已有运行直接 fine-tune（跳过主训练）
      python hct_final.py --ceiling --csv <运行目录>/val_ep200_ema_V6_ema_per_slice.csv
                                                                          # 理论上限 + 与模型对照（不训练）
      python hct_final.py --tag v6_hu4096 --set "hu_range=(-1024, 3072)"   # 按 [-1024,3072]/4096 训练和评估
      python hct_final.py --evaluate <运行目录> --set "eval_range=(-1024, 3072)"   # 已有模型换一种评估方式
      python hct_final.py --loss-shares <V5 输出目录>/v102s_5fold_fold*      # V5 各损失项占比（不训练）
      python hct_final.py --cv --tag cv_hu4096 --set "hu_range=(-1024, 3072)" --set max_patch=256 \
                        --set main_epochs=150 --set ft_epochs=50          # 5 折交叉验证（依次跑完 5 折再汇总）
      CUDA_VISIBLE_DEVICES=2 python hct_final.py --cv --fold 3 --tag cv_hu4096 ...   # 只跑第 3 折（其余参数同上）
      python hct_final.py --cv-summary --tag cv_hu4096                      # 只汇总已完成的折
      多张卡时可以开多个进程分别跑不同的实验（不同 tag）：
      CUDA_VISIBLE_DEVICES=0 python hct_final.py --tag abl_base --epoch-scale 0.375 &
      CUDA_VISIBLE_DEVICES=1 python hct_final.py --tag abl_noskip --epoch-scale 0.375 --set skip_fuse=False &
      重启后直接再运行同样的命令即可续训（已完成的运行会直接打印结果并跳过）。
    ==========================================================================
"""

import io
import os
import re
import gc
import csv
import ast
import json
import math
import time
import random
import argparse
import unicodedata
from copy import deepcopy

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
try:
    import certifi
    os.environ['SSL_CERT_FILE'] = certifi.where()
except ImportError:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_sk
from skimage.metrics import structural_similarity as ssim_sk
from skimage.metrics import mean_squared_error as mse_sk

# =============================================================================
# 配置（命令行 --set KEY=VALUE 可以覆盖任意一项）
# =============================================================================
# HPC 路径：代码 {BASE_DIR}/code，数据 {BASE_DIR}/dataset，输出 {BASE_DIR}/output/checkpoints
BASE_DIR = "/home/user/joshua82/LDCT_Project"

CFG = dict(
    # 运行标签：checkpoint 目录为 {ckpt_root}/{run_tag}。
    # 改了任何影响训练的配置就必须换 tag，否则续训时会报错拒绝（防止混用不同配置的权重）。
    run_tag='final',
    ldct_root=f"{BASE_DIR}/dataset/QD301mm",
    ndct_root=f"{BASE_DIR}/dataset/FD301mm",
    ckpt_root=f"{BASE_DIR}/output/checkpoints",
    num_workers=8,            # 数据加载进程数（HPC / A100：8；CPU 核数少时用 --set num_workers=4）
    seed=2026,

    # ---------------- 患者划分（7 训练 / 2 验证 / 1 测试）----------------
    # 训练集 = ALL_PATIENTS 中除测试、验证以外的所有患者
    test_patients=['L506'],
    val_patients=['L067', 'L096'],
    # CV1 5 折交叉验证（--cv 时使用；每折的验证患者，训练集 = 其余 7 人，测试患者不变）。
    # 9 人分 5 折、每折 2 人，L067 验证两次（第 1、5 折）。每个非测试患者至少要验证一次
    cv_folds=[['L067', 'L096'], ['L109', 'L143'], ['L192', 'L286'], ['L291', 'L310'], ['L333', 'L067']],
    epoch_scale=1.0,          # 所有 epoch 边界的缩放系数；1.0 = 与 V5 相同（共 400 轮）

    # ---------------- 进度表（T13 / T14，轮数都会乘以 epoch_scale）----------------
    max_patch=320,            # T13 主训练用到的最大 patch：320 = V5；256 = 不训练 320，256 一直训练到主训练结束
    main_epochs=300,          # T13 主训练轮数，fine-tune 从下一轮开始。V5 = 300
    ft_epochs=100,            # T13 fine-tune 轮数。V5 = 100
    init_from=None,           # T14 从已有运行的 checkpoint 直接进入 fine-tune（跳过主训练）：运行目录、
                              #     last.pth、best.pth 或 swa.pth 的路径（用绝对路径）

    # ---------------- 数据 ----------------
    in_ch=5,                  # T3 2.5D 窗口（奇数）。V5 = 3
    strict_pairing=True,      # T1 LD/ND 无法可靠配对时报错（False = 退回 V5 的截断行为）
    min_body_frac=0.3,        # T3 训练 patch 中 > -950 HU（身体，含肺）像素的最低占比；0 = 关闭
    body_crop_tries=10,
    aug_zflip=True,           # T3 随机翻转 2.5D 窗口内的切片顺序
    aug_intensity=True,       #    V5 的 ±5% 强度缩放
    hu_range=(-1000.0, 1500.0),   # E1 网络输入 / 输出的 HU 截断范围，线性映射到 [-1, 1]。V5 = (-1000, 1500)；
                                  #    论文里常见的另一种是 (-1024, 3072)。改了必须换 tag、从头训练
    eval_range=None,              # E2 评估指标的 HU 截断范围，data_range = hi - lo；None = 与 hu_range 相同。
                                  #    例如 (-1024, 3072) → data_range 4096

    # ---------------- 结构 ----------------
    bc=88, growth=32, bot_depth=4, bot_heads=8, ws=8, dec_depths=(2, 2, 2, 2),
    skip_fuse=True,           # A1
    fix_shift_mask=True,      # A2
    abs_pos=False,            # A3
    csas_pool='fixed',        # A4  'fixed' | 'adaptive'
    csg_mode='local',         # A5  'local' | 'v5'
    norm='ln',                # A6  'ln' | 'gn'
    pre_norm_block=False,     # A7
    context_cell=32,          # A4/A5 每个上下文 token 覆盖的像素边长

    # ---------------- 损失 ----------------
    # lc=Charbonnier ls=SSIM lp=Perceptual lf=FFT幅度 lw=Haar小波 ln=噪声加权L1 le=Sobel幅值 lmse=MSE
    # F1 最终方案：主训练 Charbonnier + 0.5·SSIM；fine-tune 纯 MSE（直接优化 PSNR / RMSE）。
    #    可选细节项只考虑 Haar 小波 lw（0.02~0.05），需消融确认 PSNR 不掉再开启。
    loss_main=dict(lc=1.0, ls=0.5, lp=0.0, lf=0.0, lw=0.0, ln=0.0, le=0.0, lmse=0.0),
    loss_ft=dict(lc=0.0, ls=0.0, lp=0.0, lf=0.0, lw=0.0, ln=0.0, le=0.0, lmse=1.0),
    ssim_impl='skimage',      # L2  'skimage'（与评估一致）| 'ms'（V5 的 3 尺度高斯 SSIM）

    # ---------------- 感知损失（只有 loss_main.lp 或 loss_ft.lp > 0 时才会构造 ResNet50）----------------
    perc_window=(-160.0, 240.0),  # P1 送入 ResNet50 前的 HU 窗（软组织窗 W400/L40）；None = V5 的全 HU 范围
    perc_norm='lpips',            # P2 'lpips'：特征沿通道单位化后比较 | 'mse'：V5 的特征 MSE
    perc_layers=('layer1', 'layer2', 'layer3'),
    perc_weights='imagenet_v1',   # 'imagenet_v1'（torchvision 自动下载 / 读缓存）| 本地 .pth 路径（离线集群用）
    perc_share=0.10,              # P6 自动校准的目标：感知项占总损失的比例。此时 lp 只需 > 0（相当于开关），
                                  #    实际权重由校准决定；None = 不校准，固定使用给定的 lp

    # ---------------- Batch（默认适配 A100 80GB）----------------
    # 实测（AMP，in_ch=5，RTX 3080 上）每个样本训练时约占：128²≈0.9GB、192²≈1.9GB、256²≈3.5GB、320²≈5.4GB，
    # 另有约 1.1GB（主训练）/ 1.5GB（fine-tune）的权重、梯度、Adam 状态和 EMA。
    # A100 80GB：micro-batch 取等效 batch（72/32/20/12）的一半、累积 2 步，估计峰值 30~35GB，余量充足；
    #   日志里的 VRAM 峰值确认够用后，可以不累积：--set "batch_sizes={128:72,192:32,256:20,320:12}"（估计 60~70GB）
    # 12GB 卡（RTX 3080 12GB / WSL）：--set "batch_sizes={128:8,192:2,256:2,320:1}"
    # micro-batch 最好能整除等效 batch，否则等效 batch 会向上取整（例如 32/3 → 累积 11 步 = 33）
    batch_sizes={128: 72, 192: 32, 256: 20, 320: 6},
    grad_accum=True,          # 梯度累积到 V5 的等效 batch（72/32/20/12），学习率、EMA 和进度表不用改
                              # False = 直接用小 batch 训练（每轮的优化步数会变多，与 V5 不可比）

    # ---------------- 优化 ----------------
    lr=1e-4, weight_decay=5e-5, grad_clip=0.5, ema_decay=0.999,
    ft_patch=256, ft_lr=5e-6, ft_eta_min=1e-7,
    lr_p1_ramp=True,          # T11：patch 128→192 时学习率先爬升 r 轮（False = V5：直接跳回 0.6×lr）
    ft_sched='swa_cycles',    # T12：'swa_cycles' = 等长余弦周期（长度 swa_every），周期末取 SWA 快照
                              #      'warm_restarts' = V5 的 CosineAnnealingWarmRestarts(T_0=20, T_mult)
    ft_t_mult=2,              # 只在 ft_sched='warm_restarts' 时使用

    # ---------------- 验证 / 保存（单位：epoch，会乘以 epoch_scale）----------------
    val_every_main=40,
    val_every_ft=10,
    save_every=10,
    swa_every=10,
    swa_last_n=6,
    swa_key='ema',            # SWA 平均哪组权重：'ema' | 'model'
    keep_swa_snapshots=False,
    val_subsample=2,          # 训练中验证只取每 N 张切片；最终选模型用全部切片

    # ---------------- 推理 ----------------
    infer_tile=0,             # 0 = 整图推理（显存不足时自动改为 256 分块）；>0 = 分块大小
    infer_overlap=64,
    infer_amp=True,
    test_tta=True,            # 只作用于最终的测试集评估；验证集上的评估一律不用 TTA
    test_all_candidates=False,  # True：额外报告其余候选在测试集上的结果（仅供参考，不参与选择）
    cudnn_benchmark=True,
)

# V5 对应的取值：用于打印对照；做消融时可以用 --set 逐项改回
V5_COMPAT = dict(
    in_ch=3, skip_fuse=False, fix_shift_mask=False, abs_pos=True, csas_pool='adaptive',
    csg_mode='v5', norm='gn', pre_norm_block=False, ssim_impl='ms',
    min_body_frac=0.0, aug_zflip=False, swa_key='model',
    lr_p1_ramp=False, ft_sched='warm_restarts',
    max_patch=320, main_epochs=300, ft_epochs=100, hu_range=(-1000.0, 1500.0),
    loss_main=dict(lc=1.0, ls=0.8, lp=0.05, lf=0.1, lw=0.2, ln=0.4, le=0.2, lmse=0.0),
    loss_ft=dict(lc=0.05, ls=0.0, lp=0.0, lf=0.0, lw=0.0, ln=0.0, le=0.0, lmse=1.0),
    perc_window=None, perc_norm='mse', perc_share=None,
)

# 感知损失相关配置：lp 全为 0 时不影响训练，因此不计入续训校验
PERC_KEYS = ('perc_window', 'perc_norm', 'perc_layers', 'perc_weights', 'perc_share')
PERC_LAYER_ORDER = ('layer1', 'layer2', 'layer3', 'layer4')
PERC_CALIB_BATCHES = 20          # 每个阶段开始时，用多少个训练 batch 测量各损失项
PERC_LAMBDA_STEP = 4.0           # 每轮 lp 最多变为上一轮的 4 倍或 1/4（防止个别异常轮次带偏）
PERC_LAMBDA_RANGE = (1e-6, 1e6)

# 这些配置可以在续训时修改（不影响训练轨迹），其余配置变化会被拒绝续训
RESUME_SAFE_KEYS = {
    'run_tag', 'ldct_root', 'ndct_root', 'ckpt_root', 'num_workers', 'seed',
    'val_every_main', 'val_every_ft', 'save_every', 'val_subsample',
    'infer_tile', 'infer_overlap', 'infer_amp', 'test_tta',
    'test_all_candidates', 'cudnn_benchmark', 'keep_swa_snapshots',
    'batch_sizes', 'grad_accum',   # 显存相关；开启梯度累积时等效 batch 不变，可以在别的显卡上续训
    'cv_folds',                    # 每折实际用的划分记录在配置记录的 split 里
}

# V5 的 batch（在大显存卡上一次前向的样本数）。开启 grad_accum 时作为等效 batch 的目标
V5_EFFECTIVE_BATCH = {128: 72, 192: 32, 256: 20, 320: 12}

LOSS_KEYS = ('lc', 'ls', 'lp', 'lf', 'lw', 'ln', 'le', 'lmse')

# 加入这些开关之前保存的 checkpoint 里没有它们，当时的行为等同于下面的取值（续训校验时补上）
LEGACY_FINGERPRINT_DEFAULTS = dict(lr_p1_ramp=False, ft_sched='warm_restarts',
                                   max_patch=320, main_epochs=300, ft_epochs=100, init_from=None,
                                   hu_range=[-1000.0, 1500.0], eval_range=None)

# =============================================================================
# 患者级划分：训练 / 验证 / 测试（具体名单见 CFG 的 test_patients / val_patients）
# =============================================================================
ALL_PATIENTS = ['L067', 'L096', 'L109', 'L143', 'L192',
                'L286', 'L291', 'L310', 'L333', 'L506']


def make_split(cfg):
    """返回 (train, val, test)，train 按 ALL_PATIENTS 的顺序"""
    test = list(cfg['test_patients'])
    val = list(cfg['val_patients'])
    train = [p for p in ALL_PATIENTS if p not in test and p not in val]
    return train, val, test

HU_MIN, HU_MAX = -1000.0, 1500.0   # 默认的 HU 范围（V5）；实际使用 CFG 的 hu_range / eval_range
BODY_HU = -950.0   # 高于此值视为身体（肺实质约 -850 HU 也算在内），低于则是体外空气
# E4：按 HU 固定的量（取 V5 在 [-1000, 1500] 归一化下的值），换 hu_range 时含义不变
AUG_CENTER_HU = 250.0   # aug_intensity 的缩放中心（V5：归一化 [-1, 1] 的中点 = 250 HU）
CHARB_EPS_HU = 1.25     # Charbonnier 的 eps（V5：归一化单位下的 1e-3 = 1.25 HU）


def hu_bounds(cfg):
    """E1：网络输入 / 输出的 HU 截断范围（线性映射到 [-1, 1]）"""
    lo, hi = cfg['hu_range']
    return float(lo), float(hi)


def eval_bounds(cfg):
    """E2：评估指标的 HU 截断范围，data_range = hi - lo（eval_range=None 时与 hu_range 相同）"""
    r = cfg['eval_range'] if cfg.get('eval_range') is not None else cfg['hu_range']
    return float(r[0]), float(r[1])


def hu_anchor(cfg, legacy=False):
    """E4：强度增强的缩放中心、Charbonnier 的 eps（都以 HU 表示），记入配置记录。
    legacy=True：E4 之前的实现（都按归一化单位定义，随 hu_range 变化）"""
    lo, hi = hu_bounds(cfg)
    half = (hi - lo) / 2
    center, eps = ((lo + hi) / 2, 1e-3 * half) if legacy else (AUG_CENTER_HU, CHARB_EPS_HU)
    uses_charb = any(float((cfg.get(k) or {}).get('lc', 0)) > 0 for k in ('loss_main', 'loss_ft'))
    return {'aug_center_hu': float(center) if cfg.get('aug_intensity', True) else None,
            'charb_eps_hu': float(eps) if uses_charb else None}


# =============================================================================
# 训练进度表：V5 的 epoch 边界，按 epoch_scale 缩放
# =============================================================================
def make_schedule(cfg):
    """epoch_scale=1、max_patch=320、main_epochs=300、ft_epochs=100 时与 V5 完全一致：
    warmup 10，patch 切换于 30/80/150，fine-tune 从 300 到 400。
    T13 max_patch=256：没有 320 阶段，256 的余弦段一直延续到主训练结束（p3 = ft_start）。
    T14 init_from 不为空：跳过主训练，第 1 轮就是 fine-tune（ft_start = 0）。"""
    k = float(cfg['epoch_scale'])

    def s(e):
        return max(1, int(math.floor(e * k + 0.5)))

    sch = {'warmup': s(10)}
    sch['r'] = s(5)                                      # 小重启的爬升长度
    sch['p1'] = max(sch['warmup'] + 1, s(30))            # patch 128 → 192（lr_p1_ramp 时也爬升）
    ramp1 = sch['r'] if cfg['lr_p1_ramp'] else 0
    sch['p2'] = max(sch['p1'] + ramp1 + 1, s(80))        # patch 192 → 256（LR 小重启）
    if cfg['max_patch'] >= 320:
        sch['p3'] = max(sch['p2'] + sch['r'] + 1, s(150))    # patch 256 → 320（LR 小重启）
        sch['ft_start'] = max(sch['p3'] + sch['r'] + 1, s(cfg['main_epochs']))
    else:
        sch['ft_start'] = max(sch['p2'] + sch['r'] + 1, s(cfg['main_epochs']))
        sch['p3'] = sch['ft_start']                      # 不切换到 320
    sch['ft_epochs'] = s(cfg['ft_epochs'])
    if cfg['init_from']:
        sch['ft_start'] = 0                              # 只做 fine-tune
    sch['total'] = sch['ft_start'] + sch['ft_epochs']
    sch['ft_t0'] = s(20)
    sch['swa'] = s(cfg['swa_every'])
    sch['val_main'] = s(cfg['val_every_main'])
    sch['val_ft'] = s(cfg['val_every_ft'])
    sch['save'] = s(cfg['save_every'])
    return sch


def make_lr_lambda(sch, p1_ramp=False):
    """V5 的分段余弦学习率（含两次小重启），边界取自 sch。
    p1_ramp=True（T11）：patch 128→192 时同样先线性爬升 R 轮（0.06 → 0.6），再余弦下降。
    ep 是 LambdaLR 的计数（epoch - 1），ep == P1 对应第一个 patch 192 的 epoch。"""
    W, P1, P2, P3, R, FS = (sch['warmup'], sch['p1'], sch['p2'], sch['p3'],
                            sch['r'], sch['ft_start'])
    c1 = P1 + R if p1_ramp else P1          # patch 192 余弦段的起点

    def lr_lambda(ep):
        if ep < W:
            return (ep + 1) / W
        if p1_ramp and P1 <= ep < P1 + R:
            return 0.06 + 0.54 * (ep - P1) / R
        if P2 <= ep < P2 + R:
            return 0.05 + 0.25 * (ep - P2) / R
        if P3 <= ep < P3 + R:
            return 0.02 + 0.08 * (ep - P3) / R
        for s0, s1, peak in ((W, P1, 1.00), (c1, P2, 0.60),
                             (P2 + R, P3, 0.30), (P3 + R, FS, 0.10)):
            if s0 <= ep < s1:
                t = (ep - s0) / max(1, s1 - s0)
                return peak * 0.5 * (1 + math.cos(math.pi * t))
        return 0.02

    return lr_lambda


def get_patch_size(epoch, sch):
    if epoch <= sch['p1']:
        return 128
    if epoch <= sch['p2']:
        return 192
    if epoch <= sch['p3']:
        return 256
    return 320


def epoch_patch_size(epoch, cfg, sch):
    """第 epoch 轮训练用的 patch（fine-tune 阶段用 ft_patch）"""
    return int(cfg['ft_patch']) if epoch > sch['ft_start'] else get_patch_size(epoch, sch)


def _lookup_by_patch(table, patch_size):
    """table: {patch 上限: 值}；取第一个 >= patch_size 的档位，超出最大档位时用最大档位"""
    keys = sorted(int(k) for k in table)
    for k in keys:
        if patch_size <= k:
            return int(table[k] if k in table else table[str(k)])
    k = keys[-1]
    return int(table[k] if k in table else table[str(k)])


def get_batch_size(patch_size, cfg):
    """每次前向的 micro-batch（按显存定，默认适配 12GB 显卡）"""
    return _lookup_by_patch(cfg['batch_sizes'], patch_size)


def get_accum_steps(patch_size, batch_size, cfg):
    """梯度累积步数：让等效 batch 与 V5 一致（grad_accum=False 时为 1）"""
    if not cfg['grad_accum']:
        return 1
    target = _lookup_by_patch(V5_EFFECTIVE_BATCH, patch_size)
    return max(1, math.ceil(target / max(1, batch_size)))


# =============================================================================
# 工具函数
# =============================================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def natural_key(name):
    """自然排序：'2.npy' < '10.npy'（字典序会把 '10.npy' 排在 '2.npy' 前面）"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def atomic_save(obj, path):
    """先写临时文件再替换：中途被杀也不会留下损坏的 checkpoint"""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(sd):
    return {k: v.detach().to('cpu', copy=True) for k, v in sd.items()}


def amp_ctx(device, enabled=True):
    return torch.amp.autocast(device_type=device.type, dtype=torch.float16,
                              enabled=bool(enabled) and device.type == 'cuda')


def make_scaler(device, init_scale=2.0 ** 16):
    return torch.amp.GradScaler('cuda', init_scale=init_scale,
                                enabled=(device.type == 'cuda'))


def hist_add(hist, key, epoch, value):
    hist.setdefault(key, []).append([int(epoch), float(value)])


def _infer_hw(L, hint_H=None, hint_W=None):
    if hint_H is not None and hint_W is not None:
        assert hint_H * hint_W == L, f"hint_H*hint_W={hint_H * hint_W} ≠ L={L}"
        return hint_H, hint_W
    H = int(math.isqrt(L))
    while H > 1 and L % H != 0:
        H -= 1
    return H, L // H


def _grid(n, cell):
    """边长 n 的特征图按 cell 划分后的格子数（至少 1）"""
    return max(1, int(math.floor(n / cell + 0.5)))


def GN(ch):
    """V5 的 GroupNorm，num_groups 自适应（growth=32 时每组 1 个通道，即 InstanceNorm）"""
    groups = min(32, ch)
    while ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


class LayerNorm2d(nn.LayerNorm):
    """A6：逐像素、沿通道归一化，统计量不依赖 patch 大小和图像内容"""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def make_norm(kind, ch):
    if kind == 'gn':
        return GN(ch)
    if kind == 'ln':
        return LayerNorm2d(ch)
    raise ValueError(f"未知的 norm: {kind}")


def safe_heads(dim, target_div=64):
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
# EMA（与 V5 相同：warmup 式 decay，上限 0.999）
# =============================================================================
class EMA:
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

    def state_dict_step(self):
        return {'decay': self.decay, 'step': self.step}

    def load_step(self, d):
        if d is None:
            return
        self.decay = d.get('decay', self.decay)
        self.step = d.get('step', self.step)


# =============================================================================
# 下采样：PixelUnshuffle + 1×1 conv（等价于 2×2、stride=2 的卷积）
# =============================================================================
class Down(nn.Module):
    """space-to-depth 后用 1×1 conv 把 4C 压回 C。
    注意这是有损压缩（等价于 2×2 stride-2 卷积），论文里不要写成"信息无损"。"""

    def __init__(self, ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(ch * 4, ch, 1, bias=False),
        )

    def forward(self, x):
        return self.op(x)


# =============================================================================
# RRDB Encoder（A6：归一化层可选）
# =============================================================================
class DenseLayer(nn.Module):
    def __init__(self, in_ch, growth=32, norm='ln'):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, growth, 3, padding=1, bias=False)
        self.norm = make_norm(norm, growth)
        self.act = nn.GELU()

    def forward(self, x):
        return torch.cat([x, self.act(self.norm(self.conv(x)))], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_ch, growth=32, norm='ln'):
        super().__init__()
        self.layers = nn.Sequential(
            DenseLayer(in_ch, growth, norm),
            DenseLayer(in_ch + growth, growth, norm),
            DenseLayer(in_ch + growth * 2, growth, norm),
            DenseLayer(in_ch + growth * 3, growth, norm),
        )
        self.proj = nn.Conv2d(in_ch + growth * 4, in_ch, 1, bias=False)
        self.norm = make_norm(norm, in_ch)

    def forward(self, x):
        return self.norm(self.proj(self.layers(x))) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, in_ch, growth=32, norm='ln'):
        super().__init__()
        self.db1 = DenseBlock(in_ch, growth, norm)
        self.db2 = DenseBlock(in_ch, growth, norm)
        self.db3 = DenseBlock(in_ch, growth, norm)

    def forward(self, x):
        return self.db3(self.db2(self.db1(x))) * 0.2 + x


class RRDBEncoder(nn.Module):
    def __init__(self, in_ch=1, bc=88, growth=32, norm='ln'):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, bc, 3, padding=1, bias=False),
            make_norm(norm, bc), nn.GELU())
        self.enc1 = nn.Sequential(RRDB(bc, growth, norm), RRDB(bc, growth, norm))
        self.down1 = Down(bc)
        self.enc2 = nn.Sequential(
            nn.Conv2d(bc, bc * 2, 1, bias=False), make_norm(norm, bc * 2), nn.GELU(),
            RRDB(bc * 2, growth, norm), RRDB(bc * 2, growth, norm))
        self.down2 = Down(bc * 2)
        self.enc3 = nn.Sequential(
            nn.Conv2d(bc * 2, bc * 4, 1, bias=False), make_norm(norm, bc * 4), nn.GELU(),
            RRDB(bc * 4, growth, norm), RRDB(bc * 4, growth, norm))
        self.down3 = Down(bc * 4)
        self.enc4 = nn.Sequential(
            nn.Conv2d(bc * 4, bc * 8, 1, bias=False), make_norm(norm, bc * 8), nn.GELU(),
            RRDB(bc * 8, growth, norm), RRDB(bc * 8, growth, norm))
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
# WindowAttention（与 V5 相同）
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
# SwinBlock（A2：修复 shifted-window mask）
# =============================================================================
class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, ws=8, shift=False,
                 mlp_ratio=4., drop=0., attn_drop=0., fix_mask=True):
        super().__init__()
        self.ws = ws
        self.shift = shift
        self.fix_mask = fix_mask
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, dim), nn.Dropout(drop))
        self.attn = WindowAttention(dim, ws, num_heads, attn_drop, drop)
        self._mask_cache = {}

    @staticmethod
    def _build_mask(H, W, ws, shift, device):
        """shift 必须是整数位移量。V5 在这里传入的是布尔值，切片里 -True == -1。"""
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
        return mask.masked_fill(mask != 0, -100.).masked_fill(mask == 0, 0.)

    def _get_mask(self, H, W, ws, shift, device):
        key = (H, W, ws, int(shift), str(device))
        if key not in self._mask_cache:
            self._mask_cache[key] = self._build_mask(H, W, ws, shift, device)
        return self._mask_cache[key]

    def _attend(self, x, ws, pH, pW, mask):
        C = x.shape[-1]
        xw = window_partition(x, ws)
        xw = self.attn(xw.view(-1, ws * ws, C), mask).view(-1, ws, ws, C)
        return window_reverse(xw, ws, pH, pW)

    def forward(self, x, H, W):
        if self.fix_mask:
            return self._forward_fixed(x, H, W)
        return self._forward_v5(x, H, W)

    def _forward_fixed(self, x, H, W):
        """先 pad 再 roll（与官方 Swin 一致），mask 用整数位移构建。"""
        B, L, C = x.shape
        assert L == H * W
        ws = min(self.ws, H, W)
        shift = ws // 2 if (self.shift and min(H, W) > ws) else 0

        sc = x
        x = self.norm1(x).view(B, H, W, C)
        pad_b = (ws - H % ws) % ws
        pad_r = (ws - W % ws) % ws
        if pad_b or pad_r:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, pH, pW, _ = x.shape
        if shift:
            x = torch.roll(x, (-shift, -shift), (1, 2))

        mask = self._get_mask(pH, pW, ws, shift, x.device)
        x = self._attend(x, ws, pH, pW, mask)

        if shift:
            x = torch.roll(x, (shift, shift), (1, 2))
        x = x[:, :H, :W, :].contiguous().view(B, H * W, C) + sc
        return x + self.mlp(self.norm2(x))

    def _forward_v5(self, x, H, W):
        """V5 原始实现（含 mask bug），仅用于复现 V5 / 消融对照。"""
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

        mask = self._get_mask(pH, pW, ws, shift > 0, x.device)   # V5 的 bug：传入布尔值
        x = self._attend(x, ws, pH, pW, mask)

        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W, :].contiguous()
        if shift > 0:
            x = torch.roll(x, (shift, shift), (1, 2))
        x = x.view(B, H * W, C) + sc
        return x + self.mlp(self.norm2(x))


# =============================================================================
# DualScaleBlock（A7：可选 pre-norm）
# =============================================================================
class DualScaleBlock(nn.Module):
    """局部窗口注意力 + 空洞深度卷积分支（dilation=4 的 3×3，感受野 9×9，并非全局）"""

    def __init__(self, dim, num_heads, ws=8, shift=False, drop=0., attn_drop=0.,
                 fix_mask=True, pre_norm=False):
        super().__init__()
        self.pre_norm = pre_norm
        self.local_attn = SwinBlock(dim, num_heads, ws, shift,
                                    drop=drop, attn_drop=attn_drop, fix_mask=fix_mask)
        dil = 4
        self.glob_dw = nn.Conv2d(dim, dim, 3, padding=dil, dilation=dil,
                                 groups=dim, bias=False)
        self.glob_pw = nn.Conv2d(dim, dim, 1, bias=False)
        self.glob_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        if not pre_norm:
            self.out_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        xl = self.local_attn(x, H, W)
        if self.pre_norm:
            x2d = self.glob_norm(x).transpose(1, 2).reshape(B, C, H, W)
            xg = x + self.glob_pw(self.glob_dw(x2d)).flatten(2).transpose(1, 2)
        else:
            x2d = x.transpose(1, 2).reshape(B, C, H, W)
            xg = self.glob_pw(self.glob_dw(x2d)).flatten(2).transpose(1, 2)
            xg = self.glob_norm(xg + x)
        gate = self.gate(torch.cat([xl, xg], dim=-1))
        out = gate * xl + (1 - gate) * xg
        return out if self.pre_norm else self.out_norm(out)


# =============================================================================
# CSAS（A4：kv 池化的覆盖范围固定，不随输入尺寸变化）
# =============================================================================
class CSAS(nn.Module):
    """cell=None：V5 行为（kv 自适应池化到固定 8×8 网格，覆盖范围随输入尺寸变化）
    cell=k   ：每个 kv token 固定覆盖 k×k 的特征图区域"""

    def __init__(self, dim, pool_grid=8, cell=None):
        super().__init__()
        self.pool_grid = pool_grid
        self.cell = cell
        nh = safe_heads(dim, target_div=64)
        self.nh = nh
        self.scale = (dim // nh) ** -0.5
        self.nq = nn.LayerNorm(dim)
        self.nk = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def _pool(self, kv_2d, H, W):
        if self.cell is None:
            g = min(self.pool_grid, H, W)
            return F.adaptive_avg_pool2d(kv_2d, (g, g))
        return F.adaptive_avg_pool2d(kv_2d, (_grid(H, self.cell), _grid(W, self.cell)))

    def forward(self, query, kv, H=None, W=None):
        B, Lq, C = query.shape
        H, W = _infer_hw(Lq, H, W)
        kv_2d = kv.transpose(1, 2).reshape(B, C, H, W)
        kv_flat = self._pool(kv_2d, H, W).flatten(2).transpose(1, 2)
        Lk = kv_flat.shape[1]

        nh, D = self.nh, C // self.nh
        q = self.q(self.nq(query)).view(B, Lq, nh, D).transpose(1, 2)
        k = self.k(self.nk(kv_flat)).view(B, Lk, nh, D).transpose(1, 2)
        v = self.v(kv_flat).view(B, Lk, nh, D).transpose(1, 2)

        attn = torch.softmax((q * self.scale) @ k.transpose(-2, -1), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Lq, C)
        return query + self.o(out)


# =============================================================================
# CSG（A5：残差形式 + 局部通道注意力）
# =============================================================================
class CSG(nn.Module):
    """mode='v5'   ：V5 行为（整图均值做通道注意力，乘性门控、无残差）
    mode='local'：通道注意力在 cell×cell 的局部区域上计算，输出 x + gated(x)"""

    def __init__(self, dim, r=16, mode='v5', cell=None):
        super().__init__()
        assert mode in ('v5', 'local')
        assert mode == 'v5' or cell is not None
        self.mode = mode
        self.cell = cell
        rd = max(dim // r, 4)
        self.ch_fc = nn.Sequential(
            nn.Linear(dim, rd), nn.ReLU(True), nn.Linear(rd, dim), nn.Sigmoid())
        self.sp_conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.Sigmoid())

    def forward(self, x, H, W):
        B, L, C = x.shape
        if self.mode == 'v5':
            ch = self.ch_fc(x.mean(dim=1))
            x = x * ch.unsqueeze(1)
            x2d = x.transpose(1, 2).reshape(B, C, H, W)
            sp = self.sp_conv(torch.cat(
                [x2d.mean(1, keepdim=True), x2d.max(1, keepdim=True).values], 1))
            return (x2d * sp).flatten(2).transpose(1, 2)

        x2d = x.transpose(1, 2).reshape(B, C, H, W)
        gh, gw = _grid(H, self.cell), _grid(W, self.cell)
        pooled = F.adaptive_avg_pool2d(x2d, (gh, gw))
        ch = self.ch_fc(pooled.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if (gh, gw) != (H, W):
            ch = F.interpolate(ch, size=(H, W), mode='bilinear', align_corners=False)
        y2d = x2d * ch
        sp = self.sp_conv(torch.cat(
            [y2d.mean(1, keepdim=True), y2d.amax(1, keepdim=True)], 1))
        return x + (y2d * sp).flatten(2).transpose(1, 2)


# =============================================================================
# TransformerBottleneck（A3：绝对位置编码可选）
# =============================================================================
class TransformerBottleneck(nn.Module):
    def __init__(self, dim, train_grid=16, num_heads=8, depth=4, ws=8,
                 drop=0., attn_drop=0., abs_pos=True, fix_mask=True, pre_norm=False):
        super().__init__()
        self.dim = dim
        self.train_grid = train_grid
        self.abs_pos = abs_pos
        if abs_pos:
            self.pos = nn.Parameter(torch.zeros(1, train_grid * train_grid, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)

        num_heads = safe_heads(dim, target_div=dim // max(1, num_heads))
        self.blocks = nn.ModuleList([
            DualScaleBlock(dim, num_heads, ws, shift=(i % 2 == 1),
                           drop=drop, attn_drop=attn_drop,
                           fix_mask=fix_mask, pre_norm=pre_norm)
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
        t = x.flatten(2).transpose(1, 2)
        if self.abs_pos:
            t = t + self._get_pos(H, W)
        for blk in self.blocks:
            t = blk(t, H, W)
        return self.norm(t).transpose(1, 2).reshape(B, C, H, W)


# =============================================================================
# PatchExpand（与 V5 相同）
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
# DecoderStage（A1：逐像素 skip 直连）
# =============================================================================
class DecoderStage(nn.Module):
    def __init__(self, in_dim, skip_dim, out_dim, num_heads, ws=8, depth=2,
                 drop=0., attn_drop=0., skip_fuse=True, csas_cell=None,
                 csg_mode='v5', csg_cell=None, fix_mask=True, pre_norm=False):
        super().__init__()
        self.expand = PatchExpand(in_dim, out_dim)
        self.skip_proj = nn.Linear(skip_dim, out_dim, bias=False) \
            if skip_dim != out_dim else nn.Identity()
        self.use_skip_fuse = skip_fuse
        if skip_fuse:
            self.skip_fuse = nn.Linear(out_dim, out_dim)   # 在 _init_weights 里零初始化
        self.csas = CSAS(out_dim, cell=csas_cell)
        num_heads = safe_heads(out_dim, target_div=out_dim // max(1, num_heads))
        self.blocks = nn.ModuleList([
            DualScaleBlock(out_dim, num_heads, ws, shift=(i % 2 == 1),
                           drop=drop, attn_drop=attn_drop,
                           fix_mask=fix_mask, pre_norm=pre_norm)
            for i in range(depth)])
        self.csg = CSG(out_dim, mode=csg_mode, cell=csg_cell)

    def forward(self, x, skip, H_in, W_in):
        x, H, W = self.expand(x, H_in, W_in)

        B, C_s, Hs, Ws = skip.shape
        if Hs != H or Ws != W:
            skip = F.interpolate(skip.float(), (H, W),
                                 mode='bilinear', align_corners=False)
        skip_t = self.skip_proj(skip.flatten(2).transpose(1, 2))

        if self.use_skip_fuse:
            x = x + self.skip_fuse(skip_t)        # 逐像素注入 encoder 特征
        x = self.csas(x, skip_t, H=H, W=W)        # CSAS 保留，作为全局上下文补充
        for blk in self.blocks:
            x = blk(x, H, W)
        return self.csg(x, H, W), H, W


# =============================================================================
# MultiScaleHead（与 V5 相同：残差只作用于中心切片，最后一层零初始化）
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
        feat = self.norm(tokens).transpose(1, 2).reshape(B, C, H, W)
        main = self.main(feat)
        c = x_in.shape[1]
        x_c = x_in[:, c // 2: c // 2 + 1]
        lp = F.avg_pool2d(x_c, 3, stride=1, padding=1)
        detail = self.detail(x_c - lp)
        return (x_c + main + self.alpha.clamp(0, 1) * detail).clamp(-1., 1.)


# =============================================================================
# 完整模型
# =============================================================================
class LDCTDenoiserV6(nn.Module):
    def __init__(self, in_ch=1, bc=88, growth=32,
                 bot_depth=4, bot_heads=8, ws=8,
                 dec_depths=(2, 2, 2, 2), drop=0., attn_drop=0.,
                 skip_fuse=True, fix_shift_mask=True, abs_pos=False,
                 csas_pool='fixed', csg_mode='local', norm='ln',
                 pre_norm_block=False, context_cell=32):
        super().__init__()
        self.encoder = RRDBEncoder(in_ch, bc, growth, norm=norm)
        self.bottleneck = TransformerBottleneck(
            dim=bc * 8, train_grid=16, num_heads=bot_heads,
            depth=bot_depth, ws=ws, drop=drop, attn_drop=attn_drop,
            abs_pos=abs_pos, fix_mask=fix_shift_mask, pre_norm=pre_norm_block)

        def stage(in_dim, skip_dim, out_dim, depth, stride):
            cell = max(1, context_cell // stride)   # 统一为原图上 context_cell×context_cell 像素
            return DecoderStage(
                in_dim, skip_dim, out_dim, safe_heads(out_dim), ws, depth, drop, attn_drop,
                skip_fuse=skip_fuse,
                csas_cell=cell if csas_pool == 'fixed' else None,
                csg_mode=csg_mode,
                csg_cell=cell if csg_mode == 'local' else None,
                fix_mask=fix_shift_mask, pre_norm=pre_norm_block)

        self.dec4 = stage(bc * 8, bc * 8, bc * 4, dec_depths[0], 8)
        self.dec3 = stage(bc * 4, bc * 4, bc * 2, dec_depths[1], 4)
        self.dec2 = stage(bc * 2, bc * 2, bc, dec_depths[2], 2)
        self.dec1 = stage(bc, bc, bc, dec_depths[3], 1)
        self.head = MultiScaleHead(bc, in_ch=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # head 最后一层零初始化：起点为恒等映射
        nn.init.zeros_(self.head.main[-1].weight)
        nn.init.zeros_(self.head.main[-1].bias)
        nn.init.zeros_(self.head.detail[-1].weight)
        nn.init.zeros_(self.head.detail[-1].bias)
        # A1：skip_fuse 零初始化（必须放在上面的循环之后，否则会被覆盖）
        for dec in (self.dec4, self.dec3, self.dec2, self.dec1):
            if dec.use_skip_fuse:
                nn.init.zeros_(dec.skip_fuse.weight)
                nn.init.zeros_(dec.skip_fuse.bias)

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


def build_model(cfg):
    return LDCTDenoiserV6(
        in_ch=cfg['in_ch'], bc=cfg['bc'], growth=cfg['growth'],
        bot_depth=cfg['bot_depth'], bot_heads=cfg['bot_heads'], ws=cfg['ws'],
        dec_depths=tuple(cfg['dec_depths']), drop=0., attn_drop=0.,
        skip_fuse=cfg['skip_fuse'], fix_shift_mask=cfg['fix_shift_mask'],
        abs_pos=cfg['abs_pos'], csas_pool=cfg['csas_pool'], csg_mode=cfg['csg_mode'],
        norm=cfg['norm'], pre_norm_block=cfg['pre_norm_block'],
        context_cell=cfg['context_cell'])


def describe_params(model):
    parts = {}
    for name, p in model.named_parameters():
        parts[name.split('.')[0]] = parts.get(name.split('.')[0], 0) + p.numel()
    total = sum(parts.values())
    detail = '  '.join(f"{k}={v / 1e6:.2f}M" for k, v in parts.items())
    return f"Parameters: {total / 1e6:.1f}M  ({detail})"


# =============================================================================
# 损失函数
# =============================================================================
class SSIMLossSK(nn.Module):
    """L2：与评估用的 skimage.structural_similarity 默认设置完全一致：
    7×7 均匀窗、单尺度、样本协方差、只取完整窗口覆盖的区域、data_range = hu_range 的宽度。"""

    def __init__(self, win=7, hu_range=(-1000.0, 1500.0)):
        super().__init__()
        self.win = win
        self.C1 = (0.01 * 2.0) ** 2          # 归一化后 data_range = 2
        self.C2 = (0.03 * 2.0) ** 2
        self.cov_norm = win * win / (win * win - 1)
        lo, hi = float(hu_range[0]), float(hu_range[1])
        self.shift = 1.0 + 2.0 * lo / (hi - lo)   # [-1000, 1500] 时为 0.2；[-1024, 3072] 时为 0.5

    def forward(self, x, y):
        # 归一化值 + shift = HU / ((hi - lo) / 2)：SSIM 的亮度项不是平移不变的，必须换回 HU 的零点
        x = x.float() + self.shift
        y = y.float() + self.shift
        ux = F.avg_pool2d(x, self.win, stride=1)
        uy = F.avg_pool2d(y, self.win, stride=1)
        vx = self.cov_norm * (F.avg_pool2d(x * x, self.win, stride=1) - ux * ux)
        vy = self.cov_norm * (F.avg_pool2d(y * y, self.win, stride=1) - uy * uy)
        vxy = self.cov_norm * (F.avg_pool2d(x * y, self.win, stride=1) - ux * uy)
        s = ((2 * ux * uy + self.C1) * (2 * vxy + self.C2)) / \
            ((ux * ux + uy * uy + self.C1) * (vx + vy + self.C2))
        return 1. - s.mean()


class SSIMLossMS(nn.Module):
    """V5 的 3 尺度高斯窗 SSIM 损失（ssim_impl='ms' 时使用）"""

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
        c = ldct.shape[1]
        ldct = ldct[:, c // 2: c // 2 + 1]
        mu = F.avg_pool2d(ldct, k, stride=1, padding=p)
        var = (F.avg_pool2d(ldct ** 2, k, stride=1, padding=p) - mu ** 2).clamp(0)
        w = (var / (var.mean() + 1e-6)).clamp(0.5, 3.0)
        return (F.l1_loss(pred, target, reduction='none') * w).mean()


class EdgeAwareLoss(nn.Module):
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


def unit_normalize(f, eps=1e-6):
    """沿通道把每个空间位置的特征向量单位化（LPIPS 的做法）。
    先转 fp32：AMP 下特征是 fp16，1024 个通道的平方和很容易超过 fp16 上限 65504。"""
    f = f.float()
    return f * torch.rsqrt(f.pow(2).sum(dim=1, keepdim=True) + eps)


class PerceptualLoss(nn.Module):
    """冻结的 ResNet50 特征损失（只在 lp > 0 时构造）。

    window=(lo, hi)：HU 先截到 [lo, hi] 再线性映射到 [0,1]，然后按 ImageNet 均值方差归一化。
                    默认软组织窗 [-160, 240]，窗外像素不产生感知梯度（由像素损失负责）。
    window=None    ：V5 做法，整个 HU 范围 [-1000, 1500] 映射到 [0,1]，软组织只占其中 16%，
                    20 HU 的噪声约等于 8 位图像的 2 个灰阶，ImageNet 网络几乎看不出来。
    norm='lpips'   ：每层特征沿通道单位化后取平方差、空间平均，再对各层取平均（取值 0~4）。
    norm='mse'     ：V5 做法，各层特征直接求 MSE 再平均，数值大的层会主导。
    window=None、norm='mse'、layers 取默认值时，与 V5 的 PerceptualLoss 数值完全相同。

    权重始终冻结；BN 始终使用 ImageNet 统计量（eval 模式，外部调用 .train() 也不会改变）。
    只计算到所需的最深一层，layer4 / avgpool / fc 不再计算。
    """

    def __init__(self, window=(-160.0, 240.0), norm='lpips',
                 layers=('layer1', 'layer2', 'layer3'), weights='imagenet_v1',
                 hu_range=(-1000.0, 1500.0)):
        super().__init__()
        from torchvision import models
        self.hu_lo, self.hu_hi = float(hu_range[0]), float(hu_range[1])
        layers = tuple(layers)
        if (not layers or len(set(layers)) != len(layers)
                or any(l not in PERC_LAYER_ORDER for l in layers)):
            raise ValueError(f"perc_layers 必须是 {PERC_LAYER_ORDER} 中不重复的若干项：{layers}")
        if norm not in ('lpips', 'mse'):
            raise ValueError(f"perc_norm 只能是 'lpips' 或 'mse'：{norm!r}")

        if weights == 'imagenet_v1':
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            if not os.path.isfile(str(weights)):
                raise FileNotFoundError(
                    f"perc_weights 既不是 'imagenet_v1'，也不是存在的文件：{weights}")
            net = models.resnet50(weights=None)
            sd = torch.load(weights, map_location='cpu', weights_only=False)
            if isinstance(sd, dict) and isinstance(sd.get('state_dict'), dict):
                sd = sd['state_dict']
            sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
            res = net.load_state_dict(sd, strict=False)
            missing = [k for k in res.missing_keys if not k.startswith('fc.')]
            if missing or res.unexpected_keys:
                raise RuntimeError(
                    f"{weights} 不是 torchvision ResNet50 格式的权重："
                    f"缺少 {missing[:5]}，多出 {list(res.unexpected_keys)[:5]}")
            print(f"[Perceptual] 已从本地文件加载 ResNet50 权重：{weights}")

        depth = max(PERC_LAYER_ORDER.index(l) for l in layers) + 1
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleDict({n: getattr(net, n) for n in PERC_LAYER_ORDER[:depth]})
        self.layers = layers
        self.window = None if window is None else (float(window[0]), float(window[1]))
        self.norm = norm
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        # P4：无论外部怎么调用，BN 都保持 eval（用 ImageNet 统计量，不更新 running stats）
        return super().train(False)

    def _prep(self, t):
        t = t.float()
        if self.window is None:
            v = (t + 1) / 2
        else:
            lo, hi = self.window
            hu = (t + 1) / 2 * (self.hu_hi - self.hu_lo) + self.hu_lo
            v = ((hu - lo) / (hi - lo)).clamp(0., 1.)
        return (v.repeat(1, 3, 1, 1) - self.mean) / self.std

    def _features(self, t):
        x = self.stem(self._prep(t))
        out = {}
        for name, blk in self.blocks.items():
            x = blk(x)
            if name in self.layers:
                out[name] = x
        return out

    def forward(self, x, y):
        fx = self._features(x)
        with torch.no_grad():
            fy = self._features(y)
        if self.norm == 'mse':
            return sum(F.mse_loss(fx[l], fy[l]) for l in self.layers) / len(self.layers)
        return sum((unit_normalize(fx[l]) - unit_normalize(fy[l])).pow(2).sum(dim=1).mean()
                   for l in self.layers) / len(self.layers)


def uses_perceptual(cfg):
    return cfg['loss_main']['lp'] > 0 or cfg['loss_ft']['lp'] > 0


def perc_kwargs(cfg):
    return dict(window=cfg['perc_window'], norm=cfg['perc_norm'],
                layers=tuple(cfg['perc_layers']), weights=cfg['perc_weights'],
                hu_range=hu_bounds(cfg))


class CompositeLoss(nn.Module):
    """只构造、只计算权重 > 0 的项。lc/ls/lp/lf/lw/ln/le/lmse 含义见 CFG。"""

    def __init__(self, lc=1.0, ls=0.5, lp=0., lf=0., lw=0., ln=0., le=0., lmse=0.,
                 ssim_impl='skimage', perc_kwargs=None, hu_range=(-1000.0, 1500.0)):
        super().__init__()
        self.w = dict(charb=lc, ssim=ls, perc=lp, freq=lf, wav=lw, noise=ln, edge=le, mse=lmse)
        if not any(v > 0 for v in self.w.values()):
            raise ValueError("损失权重全为 0")
        # E4：eps 固定为 1.25 HU（hu_range 默认时就是 V5 的 1e-3）
        self.charb = CharbonnierLoss(eps=CHARB_EPS_HU / ((float(hu_range[1]) - float(hu_range[0])) / 2))
        if ls > 0:
            self.ssim = SSIMLossSK(hu_range=hu_range) if ssim_impl == 'skimage' else SSIMLossMS()
        if lp > 0:
            self.perc = PerceptualLoss(**(perc_kwargs or {}))
        self.freq = FrequencyLoss()
        self.wav = HaarWaveletLoss()
        self.noise = NoiseAwareLoss()
        self.edge = EdgeAwareLoss()

    def forward(self, pred, target, ldct=None):
        w = self.w
        terms = {}
        if w['charb'] > 0:
            terms['charb'] = self.charb(pred, target)
        if w['ssim'] > 0:
            terms['ssim'] = self.ssim(pred, target)
        if w['perc'] > 0:
            terms['perc'] = self.perc(pred, target)
        if w['freq'] > 0:
            terms['freq'] = self.freq(pred, target)
        if w['wav'] > 0:
            terms['wav'] = self.wav(pred, target)
        if w['noise'] > 0 and ldct is not None:
            terms['noise'] = self.noise(pred, target, ldct)
        if w['edge'] > 0:
            terms['edge'] = self.edge(pred, target)
        if w['mse'] > 0:
            terms['mse'] = F.mse_loss(pred.float(), target.float())
        total = sum(w[k] * v for k, v in terms.items())
        subs = {k: float(v.detach()) for k, v in terms.items()}
        return total, subs


# =============================================================================
# Dataset（T1 配对 / T2 mmap 裁剪 / T3 身体区域裁剪、z 翻转）
# =============================================================================
def _norm_hu(a, lo=HU_MIN, hi=HU_MAX):
    """HU → 截断到 [lo, hi] → 线性映射到 [-1, 1]"""
    arr = np.clip(np.asarray(a, dtype=np.float32), lo, hi)
    return (arr - lo) / (hi - lo) * 2 - 1


def pair_slice_files(patient, lf, nf, strict=True):
    """lf / nf 已按自然排序。返回 [(ld_name, nd_name), ...]"""
    if set(lf) == set(nf):
        return [(f, f) for f in lf]
    common = set(lf) & set(nf)
    if common and len(common) == min(len(lf), len(nf)):
        print(f"  [警告] 患者 {patient}: 有 {abs(len(lf) - len(nf))} 个文件只在一侧出现，"
              f"按文件名配对 {len(common)} 张")
        return [(f, f) for f in lf if f in common]
    if len(lf) == len(nf):
        return list(zip(lf, nf))
    msg = (f"患者 {patient}: LDCT {len(lf)} 张 / NDCT {len(nf)} 张，"
           f"数量不一致且文件名不同，无法可靠配对")
    if strict:
        raise RuntimeError(msg + "。请检查数据，或用 --set strict_pairing=False 退回 V5 的截断行为。")
    print("  [警告] " + msg + "，按 V5 方式截断到较短的一侧")
    n = min(len(lf), len(nf))
    return list(zip(lf[:n], nf[:n]))


class LDCTDataset(Dataset):
    def __init__(self, ldct_root, ndct_root, patients, mode='train',
                 patch_size=128, in_ch=1, strict_pairing=True,
                 min_body_frac=0.0, body_crop_tries=10,
                 aug_zflip=False, aug_intensity=True, hu_range=(HU_MIN, HU_MAX)):
        assert in_ch % 2 == 1, "in_ch (2.5D 窗口) 必须是奇数"
        self.lo, self.hi = float(hu_range[0]), float(hu_range[1])
        # E4：强度缩放的中心（归一化单位）对应 AUG_CENTER_HU；hu_range 默认时为 0，与 V5 相同
        self.aug_c = (AUG_CENTER_HU - (self.lo + self.hi) / 2) / ((self.hi - self.lo) / 2)
        self.in_ch = in_ch
        self.half = in_ch // 2
        self.patch_size = patch_size
        self.is_train = (mode == 'train')
        self.min_body_frac = float(min_body_frac)
        self.body_crop_tries = max(1, int(body_crop_tries))
        self.aug_zflip = aug_zflip
        self.aug_intensity = aug_intensity

        # samples: (ld_paths[in_ch], nd_center_path, patient, slice_idx)
        self.samples = []
        avail = []
        for p in patients:
            ld = os.path.join(ldct_root, p)
            nd = os.path.join(ndct_root, p)
            if not (os.path.isdir(ld) and os.path.isdir(nd)):
                print(f"  [警告] 患者 {p} 目录不存在，已跳过")
                continue
            lf_raw = [f for f in os.listdir(ld) if f.endswith('.npy')]
            nf_raw = [f for f in os.listdir(nd) if f.endswith('.npy')]
            lf = sorted(lf_raw, key=natural_key)
            nf = sorted(nf_raw, key=natural_key)
            if lf != sorted(lf_raw) or nf != sorted(nf_raw):
                print(f"  [注意] 患者 {p}: 文件名的自然排序与字典序不同 —— "
                      f"V5 用的字典序切片顺序是错的（2.5D 相邻切片错位）")
            pairs = pair_slice_files(p, lf, nf, strict_pairing)
            if not pairs:
                print(f"  [警告] 患者 {p} 没有可用切片，已跳过")
                continue
            avail.append(p)
            n = len(pairs)
            ld_paths = [os.path.join(ld, a) for a, _ in pairs]
            nd_paths = [os.path.join(nd, b) for _, b in pairs]
            for i in range(n):
                idxs = [min(max(i + off, 0), n - 1)
                        for off in range(-self.half, self.half + 1)]
                self.samples.append(([ld_paths[j] for j in idxs], nd_paths[i], p, i))

        print(f"[{mode.upper()}] 患者={avail}  共 {len(self.samples)} 个切片对  "
              f"(2.5D in_ch={in_ch})")

    def set_patch_size(self, ps):
        self.patch_size = ps

    def __len__(self):
        return len(self.samples)

    def _pick_crop(self, nd_mm, h, w, ps):
        best = None
        for _ in range(self.body_crop_tries if self.min_body_frac > 0 else 1):
            i = random.randint(0, h - ps)
            j = random.randint(0, w - ps)
            if self.min_body_frac <= 0:
                return i, j
            frac = float((np.asarray(nd_mm[i:i + ps, j:j + ps]) > BODY_HU).mean())
            if frac >= self.min_body_frac:
                return i, j
            if best is None or frac > best[0]:
                best = (frac, i, j)
        return best[1], best[2]

    def __getitem__(self, idx):
        ld_paths, nd_path, _, _ = self.samples[idx]

        lo, hi = self.lo, self.hi
        if not (self.is_train and self.patch_size > 0):
            ld = np.stack([_norm_hu(np.load(p), lo, hi) for p in ld_paths], axis=0)
            nd = _norm_hu(np.load(nd_path), lo, hi)[None]
            return torch.from_numpy(ld), torch.from_numpy(nd)

        # 训练：mmap 只读取裁剪区域
        nd_mm = np.load(nd_path, mmap_mode='r')
        h, w = nd_mm.shape[-2:]
        ps = max((min(self.patch_size, h, w) // 16) * 16, 64)
        i, j = self._pick_crop(nd_mm, h, w, ps)
        nd = torch.from_numpy(_norm_hu(nd_mm[i:i + ps, j:j + ps], lo, hi)[None])
        ld = torch.from_numpy(np.stack(
            [_norm_hu(np.load(p, mmap_mode='r')[i:i + ps, j:j + ps], lo, hi) for p in ld_paths], axis=0))

        if random.random() > 0.5:
            ld, nd = torch.flip(ld, [-1]), torch.flip(nd, [-1])
        if random.random() > 0.5:
            ld, nd = torch.flip(ld, [-2]), torch.flip(nd, [-2])
        k = random.randint(0, 3)
        if k:
            ld, nd = torch.rot90(ld, k, [1, 2]), torch.rot90(nd, k, [1, 2])
        if self.aug_zflip and self.in_ch > 1 and random.random() > 0.5:
            ld = torch.flip(ld, [0])
        if self.aug_intensity and random.random() > 0.7:
            f = random.uniform(0.95, 1.05)
            c = self.aug_c
            if c == 0.0:            # hu_range 默认：与 V5 逐位一致
                ld = (ld * f).clamp(-1, 1)
                nd = (nd * f).clamp(-1, 1)
            else:                   # E4：以 AUG_CENTER_HU 为中心缩放，HU 上的效果与 V5 相同
                ld = ((ld - c) * f + c).clamp(-1, 1)
                nd = ((nd - c) * f + c).clamp(-1, 1)
        return ld.contiguous(), nd.contiguous()


def make_loader(dataset, batch_size, num_workers, shuffle=True):
    if shuffle and len(dataset) == 0:
        raise RuntimeError("训练集为空！请检查 ldct_root / ndct_root 路径及 .npy 文件是否存在。")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )


# =============================================================================
# 推理：整图 / 高斯加权分块 / 8 重 TTA
# =============================================================================
_GAUSSIAN_WEIGHT_CACHE = {}
_TILED_FALLBACK = {'on': False}


def _gaussian_tile_weight(tile, sigma_scale=0.125):
    key = (tile, sigma_scale)
    if key not in _GAUSSIAN_WEIGHT_CACHE:
        coords = torch.arange(tile, dtype=torch.float32) - (tile - 1) / 2
        sigma = tile * sigma_scale
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        w2d = g1d.outer(g1d)
        w2d = (w2d / w2d.max().clamp(min=1e-8)).clamp(min=1e-3)
        _GAUSSIAN_WEIGHT_CACHE[key] = w2d
    return _GAUSSIAN_WEIGHT_CACHE[key]


@torch.no_grad()
def forward_full(model, img, device, amp=True):
    """整图推理。img: (1, C, H, W)；返回 (1, 1, H, W) 的 CPU float32"""
    x = img.to(device, non_blocking=True)
    _, _, H, W = x.shape
    ph, pw = (16 - H % 16) % 16, (16 - W % 16) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    with amp_ctx(device, amp):
        y = model(x)
    return y[:, :, :H, :W].float().clamp(-1., 1.).cpu()


@torch.no_grad()
def patch_inference(model, img, tile=256, overlap=64, device='cuda', amp=True):
    """V5 的高斯加权分块推理（加 AMP）"""
    device = torch.device(device) if isinstance(device, str) else device
    _, C, H, W = img.shape
    tile = (tile // 16) * 16
    step = tile - overlap
    pad_h = (tile - H % tile) % tile if H % tile != 0 else 0
    pad_w = (tile - W % tile) % tile if W % tile != 0 else 0
    img_p = F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
    oH, oW = img_p.shape[2], img_p.shape[3]

    out_full = torch.zeros(1, 1, oH, oW)
    cnt_full = torch.zeros(1, 1, oH, oW)
    ys = list(range(0, max(oH - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(oW - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < oH:
        ys.append(oH - tile)
    if xs[-1] + tile < oW:
        xs.append(oW - tile)
    w2d = _gaussian_tile_weight(tile).view(1, 1, tile, tile)

    for y in ys:
        for x in xs:
            patch = img_p[:, :, y:y + tile, x:x + tile].to(device)
            with amp_ctx(device, amp):
                pred = model(patch)
            pred = pred.float().cpu()
            out_full[:, :, y:y + tile, x:x + tile] += pred * w2d
            cnt_full[:, :, y:y + tile, x:x + tile] += w2d
    out_full = out_full / cnt_full.clamp(min=1e-6)
    return out_full[:, :, :H, :W].clamp(-1., 1.)


@torch.no_grad()
def predict_once(model, img, device, cfg):
    tile = int(cfg['infer_tile'])
    if tile <= 0 and not _TILED_FALLBACK['on']:
        oom = False
        try:
            return forward_full(model, img, device, cfg['infer_amp'])
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            _TILED_FALLBACK['on'] = True
            torch.cuda.empty_cache()
            print("  [推理] 整图推理显存不足，之后改用 256 分块推理")
    return patch_inference(model, img, tile if tile > 0 else 256,
                           cfg['infer_overlap'], device, cfg['infer_amp'])


TTA_TRANSFORMS = [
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


@torch.no_grad()
def predict(model, img, device, cfg, use_tta=False):
    """img: (1, C, H, W) CPU；返回 (1, 1, H, W) CPU float32"""
    if not use_tta:
        return predict_once(model, img, device, cfg)
    img_d = img.to(device)
    acc = None
    for fwd, inv in TTA_TRANSFORMS:
        out = inv(predict_once(model, fwd(img_d), device, cfg))
        acc = out if acc is None else acc + out
    return (acc / len(TTA_TRANSFORMS)).clamp(-1., 1.)


# =============================================================================
# 评估
# =============================================================================
def to_hu(t, lo=HU_MIN, hi=HU_MAX):
    return (t.cpu().float().squeeze().numpy() + 1) / 2 * (hi - lo) + lo


def compute_metrics(pred_hu, target_hu, data_range=HU_MAX - HU_MIN):
    ps = psnr_sk(target_hu, pred_hu, data_range=data_range)
    ss = ssim_sk(target_hu, pred_hu, data_range=data_range)
    ms = mse_sk(target_hu, pred_hu)
    return ps, ss, ms


def protocol_text(cfg):
    """当前评估方式的文字说明，写进结果文件"""
    elo, ehi = eval_bounds(cfg)
    return f"HU 截断 [{elo:g}, {ehi:g}]，data_range={ehi - elo:g}，整张切片，逐切片平均"


@torch.no_grad()
def evaluate(model, dataset, device, cfg, save_dir, tag, use_tta=False, subsample=1,
             method_name='HCT-UNet-V6', vis_every=500):
    """E2：指标按 eval_range 计算。eval_range 与 hu_range 相同时（默认）与之前完全一致；
    不同时，参考图直接读原始 FD（不经过 hu_range 截断），模型输出与参考图都截断到 eval_range。"""
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    lo, hi = hu_bounds(cfg)
    elo, ehi = eval_bounds(cfg)
    raw_ref = (elo, ehi) != (lo, hi)
    idxs = list(range(0, len(dataset), max(1, int(subsample))))
    loader = DataLoader(Subset(dataset, idxs), batch_size=1, shuffle=False,
                        num_workers=min(2, cfg['num_workers']),
                        pin_memory=(device.type == 'cuda'))
    tta_tag = "+TTA" if use_tta else ""
    rows = []
    for k, (ldct, ndct) in enumerate(loader):
        ds_idx = idxs[k]
        patient = dataset.samples[ds_idx][2]
        pred = predict(model, ldct, device, cfg, use_tta)
        ph = to_hu(pred[0, 0], lo, hi)
        if raw_ref:
            gh = np.clip(np.squeeze(np.load(dataset.samples[ds_idx][1])).astype(np.float32), elo, ehi)
            ph = np.clip(ph, elo, ehi)
        else:
            gh = to_hu(ndct[0, 0], lo, hi)
        ps, ss, ms = compute_metrics(ph, gh, ehi - elo)
        rows.append({'slice_index': ds_idx, 'patient': patient, 'method': method_name,
                     'psnr': ps, 'ssim': ss, 'mse': ms, 'rmse': float(np.sqrt(ms))})
        if vis_every and k % vis_every == 0:
            lh = to_hu(ldct[0, ldct.shape[1] // 2], lo, hi)
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            smart_imshow(ax[0], lh, f"LDCT ({patient})")
            smart_imshow(ax[1], ph, f"Denoised\nPSNR:{ps:.2f} | SSIM:{ss:.4f} | MSE:{ms:.1f}")
            smart_imshow(ax[2], gh, "NDCT")
            plt.savefig(os.path.join(save_dir, f"{tag}_case_{ds_idx:04d}.png"),
                        dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  [{tag}{tta_tag}] {k}/{len(idxs)}  PSNR:{ps:.2f}  SSIM:{ss:.4f}  MSE:{ms:.1f}")
    if not rows:
        raise RuntimeError(f"[{tag}] 数据集为空")

    def stats(key, rs):
        v = np.array([r[key] for r in rs], dtype=np.float64)
        return float(v.mean()), float(v.std())

    avg_p, std_p = stats('psnr', rows)
    avg_s, std_s = stats('ssim', rows)
    avg_m, std_m = stats('mse', rows)
    avg_r, std_r = stats('rmse', rows)

    per_patient = {}
    for pid in sorted({r['patient'] for r in rows}):
        rs = [r for r in rows if r['patient'] == pid]
        per_patient[pid] = {'psnr': stats('psnr', rs)[0], 'ssim': stats('ssim', rs)[0],
                            'mse': stats('mse', rs)[0], 'rmse': stats('rmse', rs)[0], 'n': len(rs)}

    lines = [f"[{tag.upper()}]{tta_tag}  N={len(rows)}",
             f"  PSNR : {avg_p:.2f} ± {std_p:.2f} dB",
             f"  SSIM : {avg_s:.4f} ± {std_s:.4f}",
             f"  MSE  : {avg_m:.2f} ± {std_m:.2f}",
             f"  RMSE : {avg_r:.2f} ± {std_r:.2f} HU"]
    for pid, d in per_patient.items():
        lines.append(f"    {pid}: PSNR {d['psnr']:.2f}  SSIM {d['ssim']:.4f}  "
                     f"MSE {d['mse']:.2f}  RMSE {d['rmse']:.2f}  (n={d['n']})")
    print(f"\n{'=' * 60}\n" + "\n".join(lines) + f"\n{'=' * 60}\n")

    with open(os.path.join(save_dir, f"{tag}_results.txt"), 'w', encoding='utf-8') as f:
        f.write(f"=== HCT-UNet final (单卡 / 7-2-1) {tag.upper()}{tta_tag} ===\n")
        f.write(f"评估: {protocol_text(cfg)}\n\n")
        f.write("\n".join(lines[1:]) + "\n")
        f.write(f"N    : {len(rows)}\n")
        f.write(f"torch: {torch.__version__} | device: {device}\n")
    csv_path = os.path.join(save_dir, f"{tag}_{method_name}_per_slice.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['slice_index', 'patient', 'method', 'psnr', 'ssim', 'mse', 'rmse'])
        writer.writeheader()
        writer.writerows(rows)

    return {'psnr': avg_p, 'ssim': avg_s, 'mse': avg_m, 'rmse': avg_r,
            'psnr_std': std_p, 'ssim_std': std_s, 'mse_std': std_m, 'rmse_std': std_r,
            'n': len(rows), 'per_patient': per_patient}


def plot_history(history, save_dir):
    keys = [k for k in history if history[k]]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        xs = [e for e, _ in history[k]]
        ys = [v for _, v in history[k]]
        ax.plot(xs, ys, '-o', ms=2, lw=1.2)
        ax.set_title(k)
        ax.grid(True)
        if k == 'lr':
            ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=120)
    plt.close(fig)


def planned_lr_curve(cfg, sch):
    """按进度表算出每一轮实际使用的学习率 → [(epoch, lr)]。
    直接用训练时同样的 scheduler 在一个虚拟参数上逐轮 step，保证和真实训练一致：
    epoch 1..ft_start 用主训练的 LambdaLR，之后用 fine-tune 的 scheduler（make_ft_scheduler）。"""
    dummy = [torch.nn.Parameter(torch.zeros(1))]
    opt = optim.AdamW(dummy, lr=cfg['lr'])
    sched = optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(sch, cfg['lr_p1_ramp']))
    curve = []
    for ep in range(1, sch['total'] + 1):
        if ep == sch['ft_start'] + 1:
            opt = optim.AdamW(dummy, lr=cfg['ft_lr'])
            sched = make_ft_scheduler(opt, cfg, sch)
        curve.append((ep, opt.param_groups[0]['lr']))
        opt.step()          # 避免 "scheduler.step() 在 optimizer.step() 之前调用" 的警告
        sched.step()
    return curve


def lr_milestones(sch, p1_ramp=False):
    """进度表中的关键轮次 → [(epoch, 英文标签)]，用于画竖线"""
    if sch['ft_start'] == 0:                  # T14：只做 fine-tune
        return [(0, 'fine-tune (init_from)')]
    ms = [(sch['warmup'], 'warmup end'),
          (sch['p1'], 'patch 128→192' + (' (restart)' if p1_ramp else '')),
          (sch['p2'], 'patch 192→256 (restart)')]
    if sch['p3'] < sch['ft_start']:           # T13：max_patch=256 时没有 320 阶段
        ms.append((sch['p3'], 'patch 256→320 (restart)'))
    ms.append((sch['ft_start'], 'fine-tune'))
    return ms


def print_lr_plan(cfg, sch):
    """控制台打印各阶段的学习率（起点 → 峰值 → 终点）"""
    lr = dict(planned_lr_curve(cfg, sch))
    W, P1, P2, P3, R, FS, T = (sch['warmup'], sch['p1'], sch['p2'], sch['p3'],
                               sch['r'], sch['ft_start'], sch['total'])
    ft_seg = ('fine-tune 等长余弦周期' if cfg['ft_sched'] == 'swa_cycles' else
              f"fine-tune 余弦热重启（T_0={sch['ft_t0']}, ×{cfg['ft_t_mult']}）", FS + 1, T)
    if FS == 0:                               # T14：只做 fine-tune
        segs = [ft_seg]
    else:
        segs = [('warmup（线性升温）', 1, W),
                ('patch 128 余弦', W + 1, P1),
                ('patch 192 小重启 + 余弦' if cfg['lr_p1_ramp'] else 'patch 192 余弦', P1 + 1, P2),
                ('patch 256 小重启 + 余弦', P2 + 1, P3),
                ('patch 320 小重启 + 余弦', P3 + 1, FS),
                ft_seg]
    print("学习率计划（每轮一个值，epoch 内不变）:")
    for name, a, b in segs:
        if a > b:
            continue
        vals = [lr[e] for e in range(a, b + 1)]
        print(f"  epoch {a:>3}–{b:<3} {_pad(name, 42)} 起 {vals[0]:.2e}  最高 {max(vals):.2e}  "
              f"最低 {min(vals):.2e}  末 {vals[-1]:.2e}")
    # fine-tune 学习率重启（比上一轮高）的轮次、最后一轮的学习率、SWA 快照轮次及其学习率
    restarts = [e for e in range(FS + 2, T + 1) if lr[e] > lr[e - 1] * 1.0001]
    if restarts:
        print(f"  fine-tune 学习率重启于 epoch {restarts}")
    snaps = [e for e in range(FS + 1, T + 1) if is_swa_snapshot_epoch(e, cfg, sch)]
    snaps = snaps[-cfg['swa_last_n']:]
    print(f"  最后一轮 lr={lr[T]:.2e}（fine-tune 最低 {min(lr[e] for e in range(FS + 1, T + 1)):.2e}）| "
          f"参与 SWA 的快照 epoch {snaps}，lr " + "/".join(f"{lr[e]:.1e}" for e in snaps))


def plot_lr_curve(history, cfg, sch, save_dir):
    """lr_curve.png：灰色虚线 = 计划曲线（整个训练），彩色实线 = 已经跑过的实际学习率"""
    plan = planned_lr_curve(cfg, sch)
    actual = history.get('lr', [])
    px, py = [e for e, _ in plan], [v for _, v in plan]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    for ax, log in zip(axes, (False, True)):
        ax.axvspan(sch['ft_start'] + 0.5, sch['total'] + 0.5, color='tab:orange', alpha=0.07)
        ax.plot(px, py, '--', color='0.55', lw=1.2, label='planned')
        if actual:
            ax.plot([e for e, _ in actual], [v for _, v in actual], '-', color='tab:blue',
                    lw=1.8, label=f'actual (up to epoch {actual[-1][0]})')
        snaps = [e for e in px if is_swa_snapshot_epoch(e, cfg, sch)][-cfg['swa_last_n']:]
        ax.plot(snaps, [py[e - 1] for e in snaps], 'v', color='tab:red', ms=5,
                label='SWA snapshots' if not log else None)
        for e, name in lr_milestones(sch, cfg['lr_p1_ramp']):
            ax.axvline(e + 0.5, color='0.75', lw=0.8, ls=':')
            if not log:
                ax.text(e + 1.5, max(py) * 0.97, name, rotation=90, va='top', ha='left',
                        fontsize=7.5, color='0.4',
                        bbox=dict(fc='white', ec='none', alpha=0.75, pad=1))
        ax.grid(True, alpha=0.3)
        if log:
            ax.set_yscale('log')
            ax.set_ylabel('learning rate (log)')
        else:
            ax.set_ylabel('learning rate')
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].set_title(f"{cfg['run_tag']}  —  main: AdamW lr={cfg['lr']:.0e} (piecewise cosine)   |   "
                      + (f"fine-tune (shaded): lr={cfg['ft_lr']:.0e}, {len(ft_cycle_lengths(sch))} cosine "
                         f"cycles → SWA snapshots at cycle ends (▼)"
                         if cfg['ft_sched'] == 'swa_cycles' else
                         f"fine-tune (shaded): lr={cfg['ft_lr']:.0e}, CosineWarmRestarts "
                         f"T_0={sch['ft_t0']}, T_mult={cfg['ft_t_mult']}  (SWA snapshots ▼)"), fontsize=9)
    axes[1].set_xlabel('epoch')
    axes[1].set_xlim(0.5, sch['total'] + 0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'lr_curve.png'), dpi=130)
    plt.close(fig)


def update_curves(history, cfg, sch, save_dir):
    """训练中刷新曲线图；画图出错只打印警告，不影响训练"""
    try:
        plot_lr_curve(history, cfg, sch, save_dir)
        plot_history(history, save_dir)
    except Exception as e:  # noqa: BLE001
        print(f"  [警告] 画曲线失败（不影响训练）：{e!r}")


# =============================================================================
# 优化器
# =============================================================================
def build_param_groups(model, weight_decay=5e-5):
    """只对 ndim > 1 的参数施加 weight decay；norm、1 维参数、rpb、pos 不做 decay"""
    decay_p = [p for n, p in model.named_parameters()
               if p.requires_grad and p.ndim > 1 and 'rpb' not in n and 'pos' not in n]
    no_decay = [p for n, p in model.named_parameters()
                if p.requires_grad and (p.ndim <= 1 or 'rpb' in n or 'pos' in n)]
    return [{'params': decay_p, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.}]


def ft_cycle_lengths(sch):
    """T12：fine-tune 各周期的长度。周期从训练末尾往前排（每个 sch['swa'] 轮），
    除不尽的余数并进第一个周期，所以最后一个周期一定在最后一轮结束。
    周期至少 2 轮（epoch_scale 很小时，1 轮的周期会一直停在最低学习率）。"""
    C, n = max(2, sch['swa']), sch['ft_epochs']
    if n <= C:
        return [n]
    k, rem = divmod(n, C)
    return [C + rem] + [C] * (k - 1)


def ft_cycle_ends(sch):
    """T12：每个周期最后一轮的 epoch 编号（学习率最低，SWA 在这些轮取快照）"""
    ends, e = [], sch['ft_start']
    for L in ft_cycle_lengths(sch):
        e += L
        ends.append(e)
    return ends


def make_ft_lr_lambda(cfg, sch):
    """T12：等长余弦周期。每个周期第一轮 = ft_lr，最后一轮 = ft_eta_min"""
    lo = cfg['ft_eta_min'] / cfg['ft_lr']
    table = []
    for L in ft_cycle_lengths(sch):
        for i in range(L):
            t = i / (L - 1) if L > 1 else 1.0
            table.append(lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t)))

    def lr_lambda(k):
        return table[k] if k < len(table) else lo

    return lr_lambda


def make_ft_scheduler(optimizer_ft, cfg, sch):
    if cfg['ft_sched'] == 'swa_cycles':
        return optim.lr_scheduler.LambdaLR(optimizer_ft, make_ft_lr_lambda(cfg, sch))
    return optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer_ft, T_0=sch['ft_t0'], T_mult=cfg['ft_t_mult'], eta_min=cfg['ft_eta_min'])


def is_swa_snapshot_epoch(epoch, cfg, sch):
    """fine-tune 中哪些轮存 SWA 快照"""
    if epoch <= sch['ft_start']:
        return False
    if cfg['ft_sched'] == 'swa_cycles':
        return epoch in ft_cycle_ends(sch)
    return (epoch - sch['ft_start']) % sch['swa'] == 0 or epoch == sch['total']


def describe_ft_sched(cfg, sch):
    if cfg['ft_sched'] == 'swa_cycles':
        lens = ft_cycle_lengths(sch)
        return (f"等长余弦周期 {len(lens)} 个（长度 {lens[0]}" +
                (f"，之后 {lens[1]}" if len(lens) > 1 and lens[1] != lens[0] else "") +
                f"）{cfg['ft_lr']:.0e}→{cfg['ft_eta_min']:.0e}，周期末取 SWA 快照")
    return (f"CosineWarmRestarts T_0={sch['ft_t0']}, T_mult={cfg['ft_t_mult']}"
            f"（V5），每 {sch['swa']} 轮取 SWA 快照")


def build_finetune_components(model, device, cfg, sch):
    optimizer_ft = optim.AdamW(build_param_groups(model, weight_decay=0.),
                               lr=cfg['ft_lr'], betas=(0.9, 0.999))
    scheduler_ft = make_ft_scheduler(optimizer_ft, cfg, sch)
    criterion_ft = CompositeLoss(ssim_impl=cfg['ssim_impl'], perc_kwargs=perc_kwargs(cfg),
                                 hu_range=hu_bounds(cfg), **cfg['loss_ft']).to(device)
    return optimizer_ft, scheduler_ft, criterion_ft


# =============================================================================
# Checkpoint / SWA
# =============================================================================
def run_dir(cfg):
    return os.path.join(cfg['ckpt_root'], cfg['run_tag'])


def swa_snap_path(save_dir, epoch):
    return os.path.join(save_dir, f'swa_snap_ep{epoch:03d}.pth')


def cfg_fingerprint(cfg, sch, init_meta=None):
    fp = {k: v for k, v in cfg.items() if k not in RESUME_SAFE_KEYS}
    if not uses_perceptual(cfg):
        for k in PERC_KEYS:          # 不用感知损失时这些配置不影响训练
            fp.pop(k, None)
    fp['schedule'] = {k: sch[k] for k in ('warmup', 'p1', 'p2', 'r', 'p3', 'ft_start',
                                          'ft_epochs', 'total', 'ft_t0', 'swa')}
    fp['split'] = dict(zip(('train', 'val', 'test'), make_split(cfg)))
    fp['hu_anchor'] = hu_anchor(cfg)  # E4
    if init_meta is not None:        # T14：初始权重的来源（取自 init.pth，续训时不再读原 checkpoint）
        fp['init'] = {'source': init_meta['source'], 'source_epoch': init_meta['source_epoch']}
    return json.loads(json.dumps(fp, sort_keys=True))


def check_fingerprint(saved, current, path):
    if saved is None:
        raise RuntimeError(f"{path} 不是 V6 的 checkpoint（缺少配置记录），请换一个 --tag。")
    pre_e4 = 'hu_anchor' not in saved
    saved = {**LEGACY_FINGERPRINT_DEFAULTS, **saved}
    if pre_e4:   # E4 之前保存的：增强中心和 eps 随 hu_range 变化（hu_range 默认时与现在相同）
        saved['hu_anchor'] = hu_anchor(saved, legacy=True)
    keys = sorted(set(saved) | set(current))
    diffs = [f"{k}: checkpoint={saved.get(k)!r} / 当前={current.get(k)!r}"
             for k in keys if saved.get(k) != current.get(k)]
    if diffs:
        hint = ""
        if pre_e4 and any(d.startswith('hu_anchor:') for d in diffs):
            hint = ("\n其中 hu_anchor 一项来自 E4（强度增强中心 / Charbonnier eps 改为按 HU 固定）："
                    "这个运行是用 E4 之前的版本开始的，hu_range 不是默认值，训练方式已经变了，只能从头训练。")
        raise RuntimeError(
            f"{path} 是用不同的配置训练的，拒绝续训：\n  " + "\n  ".join(diffs) + hint +
            "\n如果要用新配置训练，请用 --tag 换一个运行标签；如果确定要放弃旧进度，删除这个 last.pth。")


# =============================================================================
# T14：从已有运行的 checkpoint 初始化，只做 fine-tune
# =============================================================================
INIT_ARCH_KEYS = ('in_ch', 'bc', 'growth', 'bot_depth', 'bot_heads', 'ws', 'dec_depths', 'skip_fuse',
                  'fix_shift_mask', 'abs_pos', 'csas_pool', 'csg_mode', 'norm', 'pre_norm_block',
                  'context_cell')


def _torch_load_cpu(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001  旧格式的文件不支持 mmap
        return torch.load(path, map_location='cpu', weights_only=False)


def _read_v6_checkpoint(path):
    """V6 的 last.pth / best.pth / swa.pth → (model 权重, EMA 权重, ema 步数, epoch, 配置记录)"""
    ck = _torch_load_cpu(path)
    if isinstance(ck, dict) and 'model' in ck and 'ema' in ck:              # last.pth
        step = (ck.get('ema_step') or {}).get('step')
        return ck['model'], ck['ema'], step, ck.get('state', {}).get('epoch'), ck.get('fingerprint')
    if isinstance(ck, dict) and isinstance(ck.get('weights'), dict):        # best.pth / swa.pth
        epoch = ck.get('epoch', (ck.get('epochs') or [None])[-1])
        fp = None
        sibling = os.path.join(os.path.dirname(os.path.abspath(path)), 'last.pth')
        if os.path.exists(sibling):                                       # 配置记录在同目录的 last.pth 里
            fp = _torch_load_cpu(sibling).get('fingerprint')
        return ck['weights'], ck['weights'], None, epoch, fp
    raise ValueError(f"{path} 不是 V6 的 checkpoint（需要 last.pth / best.pth / swa.pth 或运行目录）")


def check_init_compat(fp, cfg, path):
    """网络结构必须一致；当前的验证 / 测试患者不能出现在原运行的训练集里（否则是数据泄漏）"""
    if fp is None:
        print(f"  [注意] 找不到 {path} 对应运行的配置记录（同目录没有 last.pth），"
              f"无法核对网络结构和患者划分，请自行确认验证 / 测试患者没有参与过原运行的训练")
        return
    diffs = [f"{k}: 原运行={fp[k]!r} / 当前={cfg[k]!r}" for k in INIT_ARCH_KEYS
             if k in fp and fp[k] != json.loads(json.dumps(cfg[k]))]
    src_hu = [float(x) for x in fp.get('hu_range', LEGACY_FINGERPRINT_DEFAULTS['hu_range'])]
    if src_hu != list(hu_bounds(cfg)):       # 归一化方式不同，权重的含义就不同
        diffs.append(f"hu_range: 原运行={src_hu} / 当前={list(hu_bounds(cfg))}")
    if diffs:
        raise RuntimeError("init_from 的网络结构与当前配置不同，无法加载：\n  " + "\n  ".join(diffs))
    src_train = set((fp.get('split') or {}).get('train', []))
    leak = sorted(src_train & (set(cfg['val_patients']) | set(cfg['test_patients'])))
    if leak:
        raise RuntimeError(f"数据泄漏：{leak} 是原运行的训练患者，不能作为当前的验证 / 测试患者")


def load_init(cfg, save_dir):
    """首次运行：读取 init_from，检查后复制到 {save_dir}/init.pth；之后（包括续训）只读这份副本，
    原 checkpoint 被覆盖、继续训练或删除都不影响。返回 {'model', 'ema', 'ema_step', 'meta'}"""
    copy_path = os.path.join(save_dir, 'init.pth')
    src = str(cfg['init_from'])
    path = os.path.join(src, 'last.pth') if os.path.isdir(src) else src
    if os.path.exists(copy_path):
        init = torch.load(copy_path, map_location='cpu', weights_only=False)
        if init['meta']['source'] != os.path.abspath(path):
            raise RuntimeError(
                f"{copy_path} 来自 {init['meta']['source']}，与这次的 init_from={path} 不同。"
                f"要换初始权重请用 --tag 换一个运行标签（或删除这个运行目录）。")
        return init
    if not os.path.isfile(path):
        raise FileNotFoundError(f"init_from 指向的文件不存在：{path}")
    model_sd, ema_sd, step, epoch, fp = _read_v6_checkpoint(path)
    check_init_compat(fp, cfg, path)
    abspath = os.path.abspath(path)
    init = {'model': cpu_state(model_sd), 'ema': cpu_state(ema_sd), 'ema_step': step,
            'meta': {'source': abspath, 'source_epoch': epoch,
                     'source_run': os.path.basename(os.path.dirname(abspath))}}
    atomic_save(init, copy_path)
    return init


def save_checkpoint(path, model, ema, opt, sched, scaler, state, fingerprint):
    atomic_save({
        'model': model.state_dict(),
        'ema': ema.shadow.state_dict(),
        'ema_step': ema.state_dict_step(),
        'opt': opt.state_dict(),
        'sched': sched.state_dict(),
        'scaler': scaler.state_dict(),
        'state': state,
        'fingerprint': fingerprint,
        'version': 'v6',
    }, path)


def average_state_dicts(paths):
    """对浮点张量求算术平均；整数缓冲区（如 rpi）取最后一个快照的值"""
    avg, last = None, None
    for p in paths:
        sd = torch.load(p, map_location='cpu', weights_only=False)['weights']
        if avg is None:
            avg = {k: v.clone().double() for k, v in sd.items() if v.is_floating_point()}
        else:
            for k in avg:
                avg[k] += sd[k].double()
        last = sd
    out = {}
    for k, v in last.items():
        out[k] = (avg[k] / len(paths)).to(v.dtype) if k in avg else v.clone()
    return out


def load_or_build_swa(save_dir, state, cfg):
    swa_path = os.path.join(save_dir, 'swa.pth')
    if os.path.exists(swa_path):
        print("[SWA] 读取已有的 swa.pth")
        return torch.load(swa_path, map_location='cpu', weights_only=False)['weights']
    eps = [e for e in state['swa_epochs'] if os.path.exists(swa_snap_path(save_dir, e))]
    eps = eps[-cfg['swa_last_n']:]
    if len(eps) < 2:
        print("[SWA] fine-tune 快照不足 2 个，跳过 SWA")
        return None
    print(f"[SWA] 对 {len(eps)} 个 {cfg['swa_key']} 快照求平均: epochs {eps}")
    avg = average_state_dicts([swa_snap_path(save_dir, e) for e in eps])
    atomic_save({'weights': avg, 'epochs': eps, 'key': cfg['swa_key']}, swa_path)
    if not cfg['keep_swa_snapshots']:
        for e in eps:
            os.remove(swa_snap_path(save_dir, e))
    return avg


# =============================================================================
# P6：感知项权重自动校准
# =============================================================================
def perc_weight_for_share(subs, weights, share):
    """subs 为各项（未加权）均值。记其余各项加权和为 O、感知项为 P，
    返回使 λP / (O + λP) = share 的 λ；无法计算时返回 None。"""
    if not subs or 'perc' not in subs:
        return None
    P = subs['perc']
    O = sum(weights[k] * v for k, v in subs.items() if k != 'perc')
    if not (math.isfinite(P) and math.isfinite(O)) or P <= 1e-12 or O <= 0:
        return None
    lam = share / (1. - share) * O / P
    return min(max(lam, PERC_LAMBDA_RANGE[0]), PERC_LAMBDA_RANGE[1])


@torch.no_grad()
def measure_loss_terms(model, loader, criterion, device, n_batches=PERC_CALIB_BATCHES):
    """用当前模型在若干训练 batch 上测量各损失项的均值（只做前向，不更新参数）"""
    was_training = model.training
    model.eval()
    acc, n = {}, 0
    for bi, (ldct, ndct) in enumerate(loader):
        if bi >= n_batches:
            break
        ldct = ldct.to(device, non_blocking=True)
        ndct = ndct.to(device, non_blocking=True)
        with amp_ctx(device, True):
            _, subs = criterion(model(ldct), ndct, ldct)
        if all(math.isfinite(v) for v in subs.values()):
            for k, v in subs.items():
                acc[k] = acc.get(k, 0.) + v
            n += 1
    model.train(was_training)
    return {k: v / n for k, v in acc.items()} if n else None


def init_perc_weight(model, loader, criterion, device, share, stage, n_batches=PERC_CALIB_BATCHES):
    """阶段开始时的初始 lp：用当前模型测量各损失项，再按目标占比求 λ"""
    subs = measure_loss_terms(model, loader, criterion, device, n_batches)
    lam = perc_weight_for_share(subs, criterion.w, share)
    if lam is None:
        lam = criterion.w['perc']
        print(f"  [感知校准] {stage}: 测量失败，先沿用配置中的 lp={lam:g}，下一轮再校准")
        return lam
    other = sum(criterion.w[k] * v for k, v in subs.items() if k != 'perc')
    print(f"  [感知校准] {stage}: 用当前模型测量 {n_batches} 个 batch —— "
          f"其余各项加权和 {other:.5f}，感知项 {subs['perc']:.5f} → lp={lam:.4g}（目标占比 {share:.0%}）")
    return lam


# =============================================================================
# 单个 epoch 的训练
# =============================================================================
def run_train_epoch(model, ema, loader, optimizer, criterion, scaler, device, cfg,
                    epoch, in_ft, save_dir, accum=1):
    model.train()
    total, n_ok, n_bad, subs_acc = 0., 0, 0, {}
    ft_tag = "_ft" if in_ft else ""
    accum = max(1, int(accum))
    n_batches = len(loader)
    step = 0                       # 本轮已完成的优化步数（每 accum 个 micro-batch 一步）
    optimizer.zero_grad(set_to_none=True)
    for bi, (ldct, ndct) in enumerate(loader):
        ldct = ldct.to(device, non_blocking=True)
        ndct = ndct.to(device, non_blocking=True)

        with amp_ctx(device, True):
            pred = model(ldct)
            loss, subs = criterion(pred, ndct, ldct)

        # 梯度累积：一组 micro-batch 的梯度取平均（每轮最后一组可能不足 accum 个）
        g0 = (bi // accum) * accum
        g_size = min(accum, n_batches - g0)
        scaler.scale(loss / g_size).backward()
        del pred

        is_step = (bi + 1 - g0 == g_size)
        if is_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            step += 1

        lv = float(loss.detach())
        if math.isfinite(lv):
            total += lv
            n_ok += 1
            for k, v in subs.items():
                subs_acc[k] = subs_acc.get(k, 0.) + v
        else:
            n_bad += 1

        # 快照 / 日志按优化步数计（与 V5 每 500 / 200 个 batch 的频率一致）
        if is_step and step % 500 == 0:
            model.eval()
            with torch.no_grad(), amp_ctx(device, True):
                pred_vis = model(ldct[[0]]).float()
            model.train()
            lo, hi = hu_bounds(cfg)
            ph, gh = to_hu(pred_vis[0, 0], lo, hi), to_hu(ndct[0, 0], lo, hi)
            lh = to_hu(ldct[0, ldct.shape[1] // 2], lo, hi)
            ps, ss, ms = compute_metrics(ph, gh, hi - lo)
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            smart_imshow(ax[0], lh, "LDCT")
            smart_imshow(ax[1], ph, f"Denoised\nPSNR:{ps:.2f} | SSIM:{ss:.4f} | MSE:{ms:.1f}")
            smart_imshow(ax[2], gh, "NDCT")
            plt.savefig(os.path.join(save_dir, f"ep{epoch:03d}{ft_tag}_b{step:05d}_P{ps:.2f}_S{ss:.4f}.png"),
                        dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  [snap] ep{epoch}{ft_tag} b{step}  PSNR:{ps:.2f}  SSIM:{ss:.4f}  MSE:{ms:.1f}")

        if bi % (200 * accum) == 0:
            mem = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == 'cuda' else 0
            sub_str = "  ".join(f"{k}:{v:.5f}" for k, v in subs.items())
            n_steps = math.ceil(n_batches / accum)
            print(f"  ep{epoch} [{bi // accum}/{n_steps}]  loss:{lv:.5f}  {sub_str}  "
                  f"lr:{optimizer.param_groups[0]['lr']:.2e}  VRAM峰值:{mem:.1f}GB")

    if n_ok == 0:
        raise RuntimeError(f"epoch {epoch}: 没有有效的 batch（loss 全部为 NaN/Inf 或训练集为空）")
    if n_bad:
        print(f"  [警告] epoch {epoch}: {n_bad} 个 batch 的 loss 为 NaN/Inf（AMP 会自动跳过这些步）")
    return total / n_ok, {k: v / n_ok for k, v in subs_acc.items()}


# =============================================================================
# 单折训练
# =============================================================================
def train_run(train_patients, val_patients, test_patients, device, cfg):
    sch = make_schedule(cfg)
    total_epochs = sch['total']
    print(f"\n{'#' * 70}\n#  {cfg['run_tag']}   "
          f"({len(train_patients)} 训练 / {len(val_patients)} 验证 / {len(test_patients)} 测试)\n{'#' * 70}")
    print(f"  Train: {train_patients}\n  Val  : {val_patients}\n  Test : {test_patients}\n")

    save_dir = run_dir(cfg)
    os.makedirs(save_dir, exist_ok=True)
    done_path = os.path.join(save_dir, 'result.json')
    if os.path.exists(done_path):
        with open(done_path, 'r', encoding='utf-8') as f:
            res = json.load(f)
        print(f"[{cfg['run_tag']}] 已完成，跳过训练。PSNR={res['psnr']:.2f}  SSIM={res['ssim']:.4f}  "
              f"MSE={res['mse']:.2f}  source={res['source']}")
        return res

    seed_everything(cfg['seed'])

    ds_kw = dict(in_ch=cfg['in_ch'], strict_pairing=cfg['strict_pairing'], hu_range=hu_bounds(cfg))
    train_ds = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], train_patients, mode='train',
                           patch_size=128, min_body_frac=cfg['min_body_frac'],
                           body_crop_tries=cfg['body_crop_tries'], aug_zflip=cfg['aug_zflip'],
                           aug_intensity=cfg['aug_intensity'], **ds_kw)
    val_ds = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], val_patients, mode='val',
                         patch_size=0, **ds_kw)
    test_ds = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], test_patients, mode='test',
                          patch_size=0, **ds_kw)
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise RuntimeError("训练/验证/测试集有为空的，请检查数据路径。")

    model = build_model(cfg).to(device)
    print(describe_params(model))
    init = None
    if cfg['init_from']:                     # T14：初始权重来自已有运行，只做 fine-tune
        init = load_init(cfg, save_dir)
        model.load_state_dict(init['model'])
    ema = EMA(model, decay=cfg['ema_decay'])
    if init is not None:
        ema.shadow.load_state_dict(init['ema'])
        ema.step = init['ema_step'] if init['ema_step'] is not None else 10 ** 6   # 直接用 0.999 的衰减
        print(f"[Init] 权重来自 {init['meta']['source']}（epoch {init['meta']['source_epoch']}），"
              f"跳过主训练，直接 fine-tune {sch['ft_epochs']} 轮")
    optimizer = optim.AdamW(build_param_groups(model, cfg['weight_decay']),
                            lr=cfg['lr'], betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(sch, cfg['lr_p1_ramp']))
    criterion = None if sch['ft_start'] == 0 else \
        CompositeLoss(ssim_impl=cfg['ssim_impl'], perc_kwargs=perc_kwargs(cfg), hu_range=hu_bounds(cfg),
                      **cfg['loss_main']).to(device)
    scaler = make_scaler(device)
    ft = None
    fingerprint = cfg_fingerprint(cfg, sch, init['meta'] if init is not None else None)

    state = dict(epoch=0, in_finetune=False, best_psnr=-1.0, best_epoch=0, best_source='',
                 history={}, swa_epochs=[], batch_caps={},
                 perc_lambda={},   # P6：各阶段（'main' / 'ft'）下一轮要用的 lp
                 init=init['meta'] if init is not None else None)
    start_epoch = 1
    last_path = os.path.join(save_dir, 'last.pth')
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
        check_fingerprint(ckpt.get('fingerprint'), fingerprint, last_path)
        model.load_state_dict(ckpt['model'])
        ema.shadow.load_state_dict(ckpt['ema'])
        ema.load_step(ckpt.get('ema_step'))
        state.update(ckpt['state'])
        if state['in_finetune']:
            ft = build_finetune_components(model, device, cfg, sch)
            ft[0].load_state_dict(ckpt['opt'])
            ft[1].load_state_dict(ckpt['sched'])
        else:
            optimizer.load_state_dict(ckpt['opt'])
            scheduler.load_state_dict(ckpt['sched'])
        if ckpt.get('scaler') and scaler.is_enabled():
            scaler.load_state_dict(ckpt['scaler'])
        start_epoch = state['epoch'] + 1
        state['swa_epochs'] = [e for e in state['swa_epochs']
                               if os.path.exists(swa_snap_path(save_dir, e))]
        seed_everything(cfg['seed'] + start_epoch)
        print(f"[Resume] 已完成 epoch {state['epoch']}，从 epoch {start_epoch} 继续  "
              f"(in_finetune={state['in_finetune']}, best={state['best_psnr']:.2f}"
              f"@ep{state['best_epoch']})\n")
        del ckpt
    else:
        print("[Resume] 未找到 last.pth，从头训练\n")

    hist = state['history']
    loader, cur_ps, cur_bs = None, None, None
    update_curves(hist, cfg, sch, save_dir)
    print(f"学习率曲线: {os.path.join(save_dir, 'lr_curve.png')}（每次存档时更新）\n")

    for epoch in range(start_epoch, total_epochs + 1):
        if epoch > sch['ft_start'] and ft is None:
            state['in_finetune'] = True
            ft = build_finetune_components(model, device, cfg, sch)
            optimizer.state.clear()          # 主训练的 Adam 状态之后不再使用，释放约 0.45GB 显存
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            scaler = make_scaler(device)
            print(f"\n{'=' * 60}\n[Fine-tune] epoch {epoch} 起切换：AdamW lr={cfg['ft_lr']}  "
                  f"{describe_ft_sched(cfg, sch)}  损失={cfg['loss_ft']}\n{'=' * 60}\n")
        in_ft = state['in_finetune']
        cur_opt, cur_sched, cur_crit = ft if in_ft else (optimizer, scheduler, criterion)

        ps = cfg['ft_patch'] if in_ft else get_patch_size(epoch, sch)
        bs = min(get_batch_size(ps, cfg), state['batch_caps'].get(str(ps), 1 << 30))
        if loader is None or (ps, bs) != (cur_ps, cur_bs):
            train_ds.set_patch_size(ps)
            loader = make_loader(train_ds, bs, cfg['num_workers'], shuffle=True)
            cur_ps, cur_bs = ps, bs
            accum = get_accum_steps(ps, bs, cfg)
            print(f"[Epoch {epoch}] patch={ps}  batch={bs} × 累积 {accum} = 等效 batch {bs * accum}")

        # ---------- P6：感知项权重（自动校准时：阶段开始先测量定初值；续训时沿用断点里的值）----------
        stage = 'ft' if in_ft else 'main'
        auto_perc = cfg['perc_share'] is not None and cur_crit.w['perc'] > 0
        if auto_perc:
            if state['perc_lambda'].get(stage) is None:
                state['perc_lambda'][stage] = init_perc_weight(model, loader, cur_crit, device,
                                                               cfg['perc_share'], stage,
                                                               PERC_CALIB_BATCHES * accum)
            cur_crit.w['perc'] = state['perc_lambda'][stage]

        lr_now = cur_opt.param_groups[0]['lr']
        t_start = time.time()
        while True:
            oom = False
            try:
                avg_loss, subs_avg = run_train_epoch(model, ema, loader, cur_opt, cur_crit, scaler,
                                                     device, cfg, epoch, in_ft, save_dir, accum)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                break
            cur_opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise RuntimeError(
                    f"patch={ps} batch=1 仍然显存不足。可以减小 ft_patch / in_ch，"
                    f"或换更大显存的显卡")
            cur_bs = max(1, min(cur_bs - 1, cur_bs * 3 // 4))   # 每次降到 3/4，比直接减半损失少
            state['batch_caps'][str(ps)] = cur_bs
            del loader
            loader = make_loader(train_ds, cur_bs, cfg['num_workers'], shuffle=True)
            accum = get_accum_steps(ps, cur_bs, cfg)
            scaler = make_scaler(device, init_scale=scaler.get_scale() if scaler.is_enabled() else 2.0 ** 16)
            print(f"  [OOM] epoch {epoch}: patch={ps} 显存不足，batch 降为 {cur_bs}"
                  f"（累积 {accum}，等效 {cur_bs * accum}），重跑本轮")
        t_train = time.time() - t_start
        # T15：剩余时间按各轮 patch 面积换算（每轮对每张切片裁一个 patch，计算量与面积成正比），不含验证
        remain = t_train * sum(epoch_patch_size(e, cfg, sch) ** 2
                               for e in range(epoch + 1, total_epochs + 1)) / float(ps * ps)
        hist_add(hist, 'epoch_minutes', epoch, t_train / 60)

        hist_add(hist, 'train_loss', epoch, avg_loss)
        for k, v in subs_avg.items():
            hist_add(hist, 'loss_' + k, epoch, v)
        hist_add(hist, 'lr', epoch, lr_now)
        perc_info = ''
        if 'perc' in subs_avg and avg_loss > 0:
            # P5：本轮感知项占总损失的比例；P6：按本轮均值算出下一轮的 lp
            lam_used = cur_crit.w['perc']
            share = lam_used * subs_avg['perc'] / avg_loss
            hist_add(hist, 'perc_share', epoch, share)
            hist_add(hist, 'perc_lambda', epoch, lam_used)
            perc_info = f"\n感知项占总损失:{share:.1%}  lp={lam_used:.4g}"
            if auto_perc:
                new = perc_weight_for_share(subs_avg, cur_crit.w, cfg['perc_share'])
                if new is not None:
                    new = min(max(new, lam_used / PERC_LAMBDA_STEP), lam_used * PERC_LAMBDA_STEP)
                    state['perc_lambda'][stage] = new
                perc_info += (f"（自动校准，目标 {cfg['perc_share']:.0%}，"
                              f"下一轮 lp={state['perc_lambda'][stage]:.4g}）")
            else:
                perc_info += "（固定）"
        cur_sched.step()
        state['epoch'] = epoch
        lr_next = cur_opt.param_groups[0]['lr']
        print(f"{'=' * 60}\nEpoch {epoch}/{total_epochs}  avg_loss:{avg_loss:.5f}  "
              f"lr:{lr_now:.2e}（下一轮 {lr_next:.2e}）{perc_info}\n"
              f"本轮训练 {t_train / 60:.1f} 分钟 | 预计还需 {remain / 3600:.1f} 小时"
              f"（按 patch 面积换算，不含验证）\n{'=' * 60}\n")

        # ---------- 验证（不用 TTA） ----------
        val_now = (epoch == total_epochs or epoch == sch['ft_start'] or
                   (in_ft and (epoch - sch['ft_start']) % sch['val_ft'] == 0) or
                   (not in_ft and epoch % sch['val_main'] == 0))
        if val_now:
            r_ema = evaluate(ema.shadow, val_ds, device, cfg, save_dir, tag=f'val_ep{epoch:03d}_ema',
                             use_tta=False, subsample=cfg['val_subsample'],
                             method_name=f'V6_ema')
            r_raw = evaluate(model, val_ds, device, cfg, save_dir, tag=f'val_ep{epoch:03d}_raw',
                             use_tta=False, subsample=cfg['val_subsample'],
                             method_name=f'V6_raw')
            model.train()
            for name, r in (('ema', r_ema), ('raw', r_raw)):
                hist_add(hist, f'val_psnr_{name}', epoch, r['psnr'])
                hist_add(hist, f'val_ssim_{name}', epoch, r['ssim'])
            src, r_best = ('ema', r_ema) if r_ema['psnr'] >= r_raw['psnr'] else ('raw', r_raw)
            if r_best['psnr'] > state['best_psnr']:
                weights = (ema.shadow if src == 'ema' else model).state_dict()
                atomic_save({'weights': cpu_state(weights), 'epoch': epoch, 'psnr': r_best['psnr'],
                             'ssim': r_best['ssim'], 'source': src},
                            os.path.join(save_dir, 'best.pth'))
                state.update(best_psnr=r_best['psnr'], best_epoch=epoch, best_source=src)
                print(f"  [best] {src} PSNR={r_best['psnr']:.2f} dB @ epoch {epoch}")
            print(f"  [val ep{epoch}] EMA {r_ema['psnr']:.2f}  raw {r_raw['psnr']:.2f}  "
                  f"(best={state['best_psnr']:.2f}@ep{state['best_epoch']})")

        # ---------- SWA 快照 ----------
        snap_now = in_ft and is_swa_snapshot_epoch(epoch, cfg, sch)
        if snap_now:
            src_model = ema.shadow if cfg['swa_key'] == 'ema' else model
            atomic_save({'weights': cpu_state(src_model.state_dict()), 'epoch': epoch},
                        swa_snap_path(save_dir, epoch))
            if epoch not in state['swa_epochs']:
                state['swa_epochs'].append(epoch)
            while len(state['swa_epochs']) > cfg['swa_last_n']:
                old = state['swa_epochs'].pop(0)
                if os.path.exists(swa_snap_path(save_dir, old)):
                    os.remove(swa_snap_path(save_dir, old))

        # ---------- 断点 ----------
        if epoch % sch['save'] == 0 or val_now or snap_now or epoch == total_epochs:
            save_checkpoint(last_path, model, ema, cur_opt, cur_sched, scaler, state, fingerprint)
            update_curves(hist, cfg, sch, save_dir)

    # 释放训练用的显存
    del loader, optimizer, scheduler, criterion, ft
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    update_curves(hist, cfg, sch, save_dir)

    # ---------- SWA ----------
    swa_state = load_or_build_swa(save_dir, state, cfg)

    # ---------- 最终选择：只用验证集 ----------
    candidates = {'ema': ema.shadow, 'raw': model}
    if swa_state is not None:
        m = build_model(cfg).to(device)
        m.load_state_dict(swa_state)
        candidates['swa'] = m
    best_path = os.path.join(save_dir, 'best.pth')
    if os.path.exists(best_path) and state['best_epoch'] != state['epoch']:
        b = torch.load(best_path, map_location='cpu', weights_only=False)
        m = build_model(cfg).to(device)
        m.load_state_dict(b['weights'])
        candidates['best'] = m
    init_copy = os.path.join(save_dir, 'init.pth')
    if state.get('init') is not None and os.path.exists(init_copy):
        # T14：fine-tune 前的权重本身也参加选择；fine-tune 在验证集上没有帮助时就选它
        m = build_model(cfg).to(device)
        m.load_state_dict(torch.load(init_copy, map_location='cpu', weights_only=False)['ema'])
        candidates['init'] = m

    print(f"\n[选择] 在完整验证集上评估候选（不用 TTA）: {list(candidates)}")
    val_scores = {}
    for name, m in candidates.items():
        r = evaluate(m, val_ds, device, cfg, save_dir, tag=f'final_val_{name}',
                     use_tta=False, method_name=f'V6_{name}')
        val_scores[name] = {k: r[k] for k in ('psnr', 'ssim', 'mse', 'rmse')}
    chosen = max(val_scores, key=lambda k: val_scores[k]['psnr'])
    print("[选择] " + "  ".join(f"{k}={v['psnr']:.2f}" for k, v in val_scores.items()) +
          f"  → 选用 {chosen}")

    # ---------- 测试：只评估选中的模型（只有这里用 TTA） ----------
    r_test = evaluate(candidates[chosen], test_ds, device, cfg, save_dir, tag=f'test_final_{chosen}',
                      use_tta=cfg['test_tta'], method_name=f'V6_{chosen}')
    reference = {}
    if cfg['test_all_candidates']:
        for name, m in candidates.items():
            if name != chosen:
                r = evaluate(m, test_ds, device, cfg, save_dir, tag=f'test_ref_{name}',
                             use_tta=cfg['test_tta'], method_name=f'V6_{name}')
                reference[name] = {k: r[k] for k in ('psnr', 'ssim', 'mse', 'rmse')}

    result = {
        'psnr': r_test['psnr'], 'ssim': r_test['ssim'], 'mse': r_test['mse'], 'rmse': r_test['rmse'],
        'psnr_std': r_test['psnr_std'], 'ssim_std': r_test['ssim_std'], 'mse_std': r_test['mse_std'],
        'rmse_std': r_test['rmse_std'],
        'source': chosen,
        'test_tta': bool(cfg['test_tta']),
        'train_patients': train_patients,
        'val_patients': val_patients,
        'test_patients': test_patients,
        'val_scores': val_scores,
        'best_epoch': state['best_epoch'],
        'best_val_psnr_subsampled': state['best_psnr'],
        'per_patient': r_test['per_patient'],
        'test_reference_not_used_for_selection': reference,
        'init_from': state.get('init'),
        'schedule': {k: sch[k] for k in ('ft_start', 'ft_epochs', 'total')},
        'max_patch': cfg['max_patch'],
        'hu_range': list(hu_bounds(cfg)),
        'eval_range': list(eval_bounds(cfg)),
    }
    with open(done_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[{cfg['run_tag']}] 测试集（{chosen}{'+TTA' if cfg['test_tta'] else ''}）: "
          f"PSNR={r_test['psnr']:.2f}  SSIM={r_test['ssim']:.4f}  MSE={r_test['mse']:.2f}  "
          f"RMSE={r_test['rmse']:.2f}")
    print(f"文件保存在: {save_dir}")
    return result


# =============================================================================
# 结果汇总
# =============================================================================
def _rmse_of(d):
    """F2：读 rmse；旧版 result.json 没有这一项时，退回 sqrt(平均 MSE)（会略大于逐切片 RMSE 的均值）"""
    v = d.get('rmse')
    return float(v) if v is not None else float(np.sqrt(d['mse']))


def summarize_run(cfg, res):
    """把测试结果写成文本汇总和逐患者 CSV（存在 ckpt_root 下）"""
    if not res:
        return None
    tta = '+TTA' if res.get('test_tta') else ''
    lines = [f"=== {cfg['run_tag']}  测试集结果（模型按验证集选择：{res['source']}{tta}）===", "",
             f"划分: 训练 {res.get('train_patients', '?')}",
             f"      验证 {res['val_patients']}",
             f"      测试 {res['test_patients']}", "",
             f"评估: {protocol_text(cfg)}", "",
             f"测试集（逐切片 Mean ± Std）:",
             f"  PSNR : {res['psnr']:.2f} ± {res['psnr_std']:.2f} dB",
             f"  SSIM : {res['ssim']:.4f} ± {res['ssim_std']:.4f}",
             f"  MSE  : {res['mse']:.2f} ± {res['mse_std']:.2f}",
             f"  RMSE : {_rmse_of(res):.2f} ± {res.get('rmse_std', float('nan')):.2f} HU", "",
             "逐患者:"]
    for pid, d in sorted(res['per_patient'].items()):
        lines.append(f"  {pid}: PSNR {d['psnr']:.2f}  SSIM {d['ssim']:.4f}  MSE {d['mse']:.2f}  "
                     f"RMSE {_rmse_of(d):.2f}  n={d['n']}")
    if res.get('init_from'):
        src = res['init_from']
        lines += ["", f"初始化: {src['source']}（epoch {src['source_epoch']}），跳过主训练，只做 fine-tune"]
    lines += ["", "验证集上各候选（完整验证集，不用 TTA）:"]
    for name, v in res.get('val_scores', {}).items():
        mark = '  ← 选用' if name == res['source'] else ''
        lines.append(f"  {name:<5} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  MSE {v['mse']:.2f}  "
                     f"RMSE {_rmse_of(v):.2f}{mark}")

    text = "\n".join(lines)
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)
    os.makedirs(cfg['ckpt_root'], exist_ok=True)
    summary_path = os.path.join(cfg['ckpt_root'], f"{cfg['run_tag']}_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    with open(os.path.join(cfg['ckpt_root'], f"{cfg['run_tag']}_per_patient.csv"),
              'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['patient', 'psnr', 'ssim', 'mse', 'rmse', 'n'])
        for pid, d in sorted(res['per_patient'].items()):
            writer.writerow([pid, d['psnr'], d['ssim'], d['mse'], _rmse_of(d), d['n']])
    print(f"\n汇总结果已保存至: {summary_path}")
    return res

# =============================================================================
# 工具：V5 训练时各损失项占总损失的比例（不训练）
#   python hct_final.py --loss-shares <V5 折目录 | V5 checkpoint (.pth) | V5 训练日志> [...]
#   折目录 / checkpoint：读 checkpoint 里的 history（每轮全部 batch 的均值，精确）
#   训练日志：解析每 200 个 batch 打印一次的那一行（4 位小数，近似）
# =============================================================================
V5_FT_START = 300
V5_STAGES = ((1, 30, 'patch 128'), (31, 80, 'patch 192'), (81, 150, 'patch 256'),
             (151, 300, 'patch 320'), (301, 10 ** 9, 'fine-tune'))
TERM_WEIGHT_KEY = dict(charb='lc', ssim='ls', perc='lp', freq='lf', wav='lw',
                       noise='ln', edge='le', mse='lmse')
_RE_FOLD = re.compile(r'#\s*Fold\s+(\d+)/\d+')
_RE_BATCH = re.compile(r'\bep(\d+)\s+\[\d+/\d+\]\s+loss:(\S+)\s+(.*?)\s*VRAM:')
_RE_KV = re.compile(r'([A-Za-z_]+):(\S+)')


def _v5_latest_ckpt(fold_dir):
    """V5 折目录里 epoch 最大的 checkpoint（同一 epoch 优先 ckpt_ep*）"""
    best, best_key = None, None
    for name in os.listdir(fold_dir):
        m = re.match(r'(?:ckpt_ep|best_P[\d.]+_ep)(\d+)', name)
        if not (m and name.endswith('.pth')):
            continue
        key = (int(m.group(1)), name.startswith('ckpt_ep'))
        if best_key is None or key > best_key:
            best, best_key = os.path.join(fold_dir, name), key
    return best


def _rows_from_ckpt(path):
    """V5 checkpoint 的 history → [(fold, epoch, 总损失, {项: 未加权均值})]"""
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except Exception:
        ck = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ck, dict) or 'history' not in ck:
        if isinstance(ck, dict) and isinstance(ck.get('state'), dict) and 'history' in ck['state']:
            raise ValueError("这是 V6 的 checkpoint；V6 的训练日志每轮已经直接打印感知项占比和 lp")
        raise ValueError("文件里没有 history，不是 V5 训练过程中保存的 checkpoint")
    h = ck['history']
    rows, skipped = [], []
    for i, loss in enumerate(h.get('train_loss', [])):
        terms = {k: float(h[k][i]) for k in TERM_WEIGHT_KEY if k in h and i < len(h[k])}
        loss = float(loss)
        if not (math.isfinite(loss) and loss > 0 and all(math.isfinite(v) for v in terms.values())):
            skipped.append(i + 1)
            continue
        rows.append((None, i + 1, loss, terms))
    if skipped:
        print(f"  [注意] {os.path.basename(path)}: epoch {skipped[:10]}{'…' if len(skipped) > 10 else ''} "
              f"的损失均值是 NaN/Inf，已跳过")
    return rows


def _rows_from_log(path):
    """V5 训练日志 → 每个 (fold, epoch) 上所有打印行的均值"""
    acc, fold, is_v6 = {}, None, False
    with open(path, encoding='utf-8', errors='replace') as f:
        for raw in f:
            for line in raw.split('\r'):
                if '与 V5 的差异' in line:
                    is_v6 = True
                m = _RE_FOLD.search(line)
                if m:
                    fold = int(m.group(1)) - 1
                    continue
                m = _RE_BATCH.search(line)
                if not m:
                    continue
                try:
                    loss = float(m.group(2))
                    terms = {k: float(v) for k, v in _RE_KV.findall(m.group(3))
                             if k in TERM_WEIGHT_KEY}
                except ValueError:
                    continue
                if not (math.isfinite(loss) and loss > 0
                        and all(math.isfinite(v) for v in terms.values())):
                    continue
                a = acc.setdefault((fold, int(m.group(1))), [0, 0., {}])
                a[0] += 1
                a[1] += loss
                for k, v in terms.items():
                    a[2][k] = a[2].get(k, 0.) + v
    if is_v6:
        raise ValueError("这是 V6 的训练日志；V6 每轮已经直接打印感知项占比和 lp")
    keys = sorted(acc, key=lambda t: (-1 if t[0] is None else t[0], t[1]))
    return [(fd, ep, acc[(fd, ep)][1] / acc[(fd, ep)][0],
             {k: v / acc[(fd, ep)][0] for k, v in acc[(fd, ep)][2].items()})
            for fd, ep in keys]


def _pad(s, n, left=True):
    """按终端显示宽度补空格（中文字符占 2 列）"""
    w = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
    return s + ' ' * max(0, n - w) if left else ' ' * max(0, n - w) + s


def _term_shares(loss, terms, weights):
    """各项加权后占总损失的比例（只列权重 > 0 的项）"""
    return {k: weights[TERM_WEIGHT_KEY[k]] * v / loss for k, v in terms.items()
            if weights[TERM_WEIGHT_KEY[k]] > 0}


def _report_shares(label, source, rows, main_w, ft_w, exact):
    """打印一组（一折）的分阶段占比表，返回逐轮 CSV 行。
    exact=True：数据来自 checkpoint（精确）；False：来自日志（每个数只保留 4 位小数）"""
    weights_of = lambda ep: main_w if ep <= V5_FT_START else ft_w  # noqa: E731
    cols = [k for k in TERM_WEIGHT_KEY if main_w[TERM_WEIGHT_KEY[k]] > 0 or ft_w[TERM_WEIGHT_KEY[k]] > 0]
    eps = [r[1] for r in rows]
    print(f"\n=== {label}（{source}，epoch {min(eps)}–{max(eps)}，共 {len(rows)} 轮）===")
    print("  " + _pad('阶段', 22) + "".join(f"{k:>8}" for k in cols) + _pad('合计', 8, left=False))
    for s, e, name in V5_STAGES:
        sel = [r for r in rows if s <= r[1] <= e]
        if not sel:
            continue
        loss = sum(r[2] for r in sel) / len(sel)
        terms = {k: sum(r[3].get(k, 0.) for r in sel) / len(sel) for k in cols}
        sh = _term_shares(loss, terms, weights_of(sel[0][1]))
        rng = f"ep{sel[0][1]}–{sel[-1][1]} {name}"
        print("  " + f"{rng:<22}" + "".join(f"{sh[k]:>8.1%}" if k in sh else f"{'—':>8}" for k in cols)
              + f"{sum(sh.values()):>8.1%}")

    csv_rows, n_bad, worst = [], 0, 0.
    for fd, ep, loss, terms in rows:
        wts = weights_of(ep)
        sh = _term_shares(loss, terms, wts)
        csv_rows.append([label, ep, loss] + [sh.get(k, 0.) for k in TERM_WEIGHT_KEY] + [sum(sh.values())])
        # 自检：总损失应等于按权重重算的加权和。日志里每个数最多有 ±0.00005 的舍入误差
        resid = abs(loss - sum(wts[TERM_WEIGHT_KEY[k]] * v for k, v in terms.items()))
        tol = 1e-4 * loss if exact else 1.5 * 0.5e-4 * (1 + sum(v for v in wts.values() if v > 0))
        if resid > tol:
            n_bad += 1
            worst = max(worst, resid / loss)
    main = [r for r in csv_rows if r[1] <= V5_FT_START]
    if main:
        perc = [r[3 + list(TERM_WEIGHT_KEY).index('perc')] for r in main]
        print(f"  主训练阶段感知项占总损失：平均 {sum(perc) / len(perc):.1%}，"
              f"逐轮范围 {min(perc):.1%} – {max(perc):.1%}（V6 自动校准的默认目标是 10%）")
    if not exact and any(r[1] > V5_FT_START for r in rows):
        print("  注：日志只保留 4 位小数，fine-tune 阶段的损失很小，这一行只是粗略估计")
    if n_bad:
        print(f"  [警告] 有 {n_bad} 轮的总损失与按权重重算的结果对不上（最大相差 {worst:.1%}）："
              f"这次训练用的权重可能不是 V5 的默认值，请用 --loss-weights 指定")
    return csv_rows


def analyze_loss_shares(paths, weights_str=None):
    main_w = dict(V5_COMPAT['loss_main'])
    ft_w = dict(V5_COMPAT['loss_ft'])
    if weights_str:
        for item in weights_str.split(','):
            if not item.strip():
                continue
            k, v = item.split('=', 1)
            if k.strip() not in main_w:
                raise KeyError(f"--loss-weights 里的未知项：{k}（可用：{', '.join(LOSS_KEYS)}）")
            main_w[k.strip()] = float(v)
    print("主训练阶段权重（epoch ≤ 300）: " + ", ".join(f"{k}={v:g}" for k, v in main_w.items() if v > 0))
    print("fine-tune 权重（epoch > 300） : " + ", ".join(f"{k}={v:g}" for k, v in ft_w.items() if v > 0))

    all_rows = []
    for path in paths:
        if os.path.isdir(path):
            ckpt = _v5_latest_ckpt(path)
            if ckpt is None:
                print(f"\n[跳过] {path}：目录里没有 V5 的 ckpt_ep*.pth / best_P*_ep*.pth")
                continue
            m = re.search(r'fold(\d+)', os.path.basename(os.path.normpath(path)))
            groups = {int(m.group(1)) if m else None: _rows_from_ckpt(ckpt)}
            label = os.path.join(os.path.basename(os.path.normpath(path)), os.path.basename(ckpt))
            source, exact = 'checkpoint 里每轮全部 batch 的均值', True
        elif path.endswith(('.pth', '.pt')):
            groups = {None: _rows_from_ckpt(path)}
            label, source, exact = os.path.basename(path), 'checkpoint 里每轮全部 batch 的均值', True
        else:
            groups = {}
            for row in _rows_from_log(path):
                groups.setdefault(row[0], []).append(row)
            label, source, exact = os.path.basename(path), '日志中每 200 个 batch 打印一次的数值，近似', False
        if not groups or not any(groups.values()):
            print(f"\n[跳过] {path}：没有找到可用的数据")
            continue
        for fold, rows in sorted(groups.items(), key=lambda t: -1 if t[0] is None else t[0]):
            name = label if (fold is None or len(groups) == 1) else f"{label} · Fold {fold}"
            all_rows += _report_shares(name, source, rows, main_w, ft_w, exact)

    if all_rows:
        out = os.path.abspath('v5_loss_shares.csv')
        with open(out, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['source', 'epoch', 'total_loss'] + [f'share_{k}' for k in TERM_WEIGHT_KEY]
                       + ['sum_of_shares'])
            w.writerows(all_rows)
        print(f"\n逐轮数据已写入: {out}")
    return all_rows


# =============================================================================
# C1：当前评估方式下的理论上限（不训练，不需要 GPU）
#   python hct_final.py --ceiling [--csv 逐切片 CSV ...] [--split val|test|all] [--subsample N]
# =============================================================================
# 常见的几种评估方式。主评估方式由 eval_range（默认 = hu_range）决定；其余几种只算 LDCT 输入的指标，
# 用来和论文表格里的 "LDCT" 行对照，判断论文用的是哪种
CEILING_PROTOCOLS = (('hu2500', -1000.0, 1500.0, '截断 [-1000, 1500]，data_range 2500'),
                     ('hu4096', -1024.0, 3072.0, '截断 [-1024, 3072]，data_range 4096'),
                     ('win400', -160.0, 240.0, '腹部窗 [-160, 240]，data_range 400'))
WIDE_PROTOCOLS = ('hu2500', 'hu4096')   # 截断少、噪声模型基本成立，给出上限；腹部窗截断太多，不给


def _other_protocols(cfg):
    main = eval_bounds(cfg)
    return [p for p in CEILING_PROTOCOLS if (p[1], p[2]) != main]


def oracle_ssim_estimate(fd_hu, ld_hu, data_range, r=3.0, win=7, smooth=15):
    """只用 FD 和 LD 估计"理想去噪器"的 SSIM（与 skimage 默认设置一致：7×7 均匀窗、样本协方差）。
    模型：FD = c + n1，LD = FD + n2；n2 与 (c, n1) 独立，方差为 n1 的 r 倍，空间相关性相同。
    理想去噪器 x* = E[FD | LD, c] = c + (n1 + n2)/(1 + r)。逐窗口把期望值代入 SSIM 公式：
      σx² = σxy = s² + v/(1+r)，σy² 取 FD 的实际窗口方差，s² = max(σy² − v, 0)，v = 窗口内 n1 的方差；
      亮度项 = 1 − (μx−μy)²/(μx²+μy²+C1)，E[(μx−μy)²] = r/(1+r)·m，m = n1 窗口均值的方差。
    v、m 由 d = LD − FD 的窗口统计量除以 r 得到，并在 smooth×smooth 邻域内平均以降低估计噪声。
    在已知真值的合成数据上，估计值比真实值高 0.001~0.013（偏乐观），真实上限只会更低。"""
    from scipy.ndimage import uniform_filter
    y = np.asarray(fd_hu, dtype=np.float64)
    d = np.asarray(ld_hu, dtype=np.float64) - y
    n_px = win * win
    cov_norm = n_px / (n_px - 1)
    uy = uniform_filter(y, win)
    vy = cov_norm * (uniform_filter(y * y, win) - uy * uy)
    ud = uniform_filter(d, win)
    vd = cov_norm * (uniform_filter(d * d, win) - ud * ud)
    v = uniform_filter(vd, smooth) / r
    m = uniform_filter(ud * ud, smooth) / r
    sx = np.maximum(vy - v, 0.0) + v / (1 + r)
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    lum = 1 - (r / (1 + r)) * m / (2 * uy * uy + C1)
    cs = np.minimum((2 * sx + C2) / (sx + vy + C2), 1.0)   # 真实的 SSIM 结构项不会超过 1
    S = lum * cs
    p = (win - 1) // 2
    return float(S[p:-p, p:-p].mean())


def _range_penalty(fd, lo, hi):
    """网络只能输出 [lo, hi]：参考图里超出这个范围的部分，任何输出都补不上。
    返回 (这部分最少造成的 MSE，超出范围的像素比例)"""
    near = np.clip(fd, lo, hi)
    return float(np.mean((fd - near) ** 2)), float(np.mean(fd != near))


def _ceiling_slice(ld_raw, nd_raw, r, cfg):
    """一张切片：LDCT 输入（2.5D 窗口的中心切片）的指标 + 理想去噪器的上限。
    主评估方式的处理与 evaluate() 完全相同"""
    lo, hi = hu_bounds(cfg)
    elo, ehi = eval_bounds(cfg)
    if (elo, ehi) == (lo, hi):          # 与 evaluate() 相同：归一化 → 反归一化
        lh = to_hu(torch.from_numpy(_norm_hu(ld_raw, lo, hi)), lo, hi)
        gh = to_hu(torch.from_numpy(_norm_hu(nd_raw, lo, hi)), lo, hi)
    else:                               # 与 evaluate() 的原始参考图模式相同
        lh = np.clip(np.asarray(ld_raw, dtype=np.float32), elo, ehi)
        gh = np.clip(np.asarray(nd_raw, dtype=np.float32), elo, ehi)
    p, s, mse = compute_metrics(lh, gh, ehi - elo)
    row = {'ld_psnr': float(p), 'ld_ssim': float(s), 'ld_mse': float(mse),
           'bound_psnr': float(p) + 10 * math.log10(1 + r) if mse > 0 else float('nan'),
           'oracle_ssim': oracle_ssim_estimate(gh, lh, ehi - elo, r)}
    if elo < lo or ehi > hi:
        row['range_mse'], row['range_frac'] = _range_penalty(np.asarray(gh, dtype=np.float64), lo, hi)
    ld64 = np.asarray(ld_raw, dtype=np.float64)
    nd64 = np.asarray(nd_raw, dtype=np.float64)
    for name, plo, phi, _ in _other_protocols(cfg):
        a, b = np.clip(ld64, plo, phi), np.clip(nd64, plo, phi)
        mse_o = float(np.mean((a - b) ** 2))
        row[f'{name}_ld_psnr'] = 10 * math.log10((phi - plo) ** 2 / mse_o) if mse_o > 0 else float('nan')
        row[f'{name}_ld_ssim'] = float(ssim_sk(b, a, data_range=phi - plo))
        if name in WIDE_PROTOCOLS:
            row[f'{name}_bound_psnr'] = row[f'{name}_ld_psnr'] + 10 * math.log10(1 + r)
            row[f'{name}_oracle_ssim'] = oracle_ssim_estimate(b, a, phi - plo, r)
        if plo < lo or phi > hi:        # 比网络的输出范围宽
            row[f'{name}_range_mse'], row[f'{name}_range_frac'] = _range_penalty(b, lo, hi)
    return row


def _mean_of(rows, key):
    vals = [x[key] for x in rows if key in x and math.isfinite(x[key])]
    return float(np.mean(vals)) if vals else float('nan')


def _report_ceiling(title, rows, gain, cfg, model=None):
    """model = (每张切片的 PSNR 列表, SSIM 列表, MSE 列表)，与 rows 一一对应"""
    lo, hi = hu_bounds(cfg)
    elo, ehi = eval_bounds(cfg)
    w = 26
    print(f"\n=== {title} ===")
    print("  " + _pad('', w) + f"{'PSNR (dB)':>10}{'SSIM':>10}")
    ld_p, ld_s = _mean_of(rows, 'ld_psnr'), _mean_of(rows, 'ld_ssim')
    bd_p, or_s = _mean_of(rows, 'bound_psnr'), _mean_of(rows, 'oracle_ssim')
    print("  " + _pad('LDCT 输入', w) + f"{ld_p:>10.2f}{ld_s:>10.4f}")
    if model is not None:
        mp, ms = float(np.mean(model[0])), float(np.mean(model[1]))
        print("  " + _pad('模型（CSV 中的结果）', w) + f"{mp:>10.2f}{ms:>10.4f}")
    print("  " + _pad('理想去噪器（上限）', w) + f"{bd_p:>10.2f}{or_s:>10.4f} *")
    if model is not None:
        print(f"  → 模型比 LDCT 输入高 {mp - ld_p:+.2f} dB（理论上最多 +{gain:.2f} dB）；"
              f"离上限还差 PSNR {bd_p - mp:.2f} dB、SSIM {or_s - ms:.4f}")
    if 'range_mse' in rows[0]:
        print(f"  注意：网络输出范围 [{lo:g}, {hi:g}] 比评估范围窄，覆盖不到 {_mean_of(rows, 'range_frac'):.1%} 的 FD 像素，"
              f"模型结果里因此至少多出 {_mean_of(rows, 'range_mse'):.1f} HU² 的误差")
    for pid in sorted({x['patient'] for x in rows}):
        idx = [i for i, x in enumerate(rows) if x['patient'] == pid]
        rs = [rows[i] for i in idx]
        line = (f"    {pid} (n={len(rs)}): LDCT {_mean_of(rs, 'ld_psnr'):.2f} / {_mean_of(rs, 'ld_ssim'):.4f}"
                f"   上限 {_mean_of(rs, 'bound_psnr'):.2f} / {_mean_of(rs, 'oracle_ssim'):.4f}")
        if model is not None:
            line += (f"   模型 {np.mean([model[0][i] for i in idx]):.2f} / "
                     f"{np.mean([model[1][i] for i in idx]):.4f}")
        print(line)
    print("  LDCT 输入在其他评估方式下（和论文表格里的 LDCT 行对照，判断论文用的是哪种）:")
    same_range = (elo, ehi) == (lo, hi)
    for name, plo, phi, desc in _other_protocols(cfg):
        line = (f"    {_pad(desc, 36)} PSNR {_mean_of(rows, name + '_ld_psnr'):6.2f}  "
                f"SSIM {_mean_of(rows, name + '_ld_ssim'):.4f}")
        if name in WIDE_PROTOCOLS:
            line += (f"   上限 PSNR {_mean_of(rows, name + '_bound_psnr'):.2f}  "
                     f"SSIM {_mean_of(rows, name + '_oracle_ssim'):.4f} *")
        print(line)
        if name + '_range_mse' in rows[0]:
            pen = [x[name + '_range_mse'] for x in rows]
            print(f"      网络输出范围 [{lo:g}, {hi:g}] 覆盖不到其中 {_mean_of(rows, name + '_range_frac'):.1%} 的 FD 像素："
                  f"仅这一项，MSE 至少增加 {np.mean(pen):.1f} HU²")
            ok = (model is not None and same_range and plo <= elo and phi >= ehi
                  and all(math.isfinite(v) for v in model[2]))
            if ok:      # 主评估范围内的误差不变，再加上覆盖不到的部分
                est = np.mean([10 * math.log10((phi - plo) ** 2 / (m + d)) for m, d in zip(model[2], pen)])
                print(f"      → 现在的模型直接按这种方式评估，PSNR 估计约 {est:.2f} dB（偏乐观，准确值用 --evaluate）；"
                      f"要去掉这部分损失，需要用 --set \"hu_range=({plo:g}, {phi:g})\" 重新训练")


def _read_slice_csv(path):
    """evaluate() 输出的逐切片 CSV → [(slice_index, patient, psnr, ssim, mse)]"""
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    need = {'slice_index', 'patient', 'psnr', 'ssim'}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{path} 不是 evaluate() 输出的逐切片 CSV（需要列 {sorted(need)}）")
    return [(int(x['slice_index']), x['patient'], float(x['psnr']), float(x['ssim']),
             float(x.get('mse') or 'nan')) for x in rows]


def analyze_ceiling(cfg, csv_paths=None, split='all', subsample=1, dose=0.25):
    r = 1.0 / dose - 1.0
    gain = 10 * math.log10(1 + r)
    _, val_p, test_p = make_split(cfg)
    groups = {'val': val_p, 'test': test_p}
    print("理论上限（--ceiling）")
    print(f"  前提：LD 是在 FD 的投影数据上插入噪声得到的 {dose:g} 剂量图像（Mayo 2016 的做法），"
          f"插入的噪声方差是 FD 自身噪声的 {r:g} 倍。")
    print("  理想去噪器 = 已知真实无噪图像时对 FD 的最小均方误差估计。参考图 FD 本身带噪声，所以它的 MSE")
    print(f"  也只能降到 LDCT 输入的 1/{1 + r:g}：PSNR 上限 = LDCT 输入的 PSNR + {gain:.2f} dB。"
          f"更大的模型、更长的训练都不会超过它。")
    print(f"  （若实际插入噪声的方差是 FD 的 {r + 1:g} 倍，上限再高 {10 * math.log10((2 + r) / (1 + r)):.2f} dB）")
    print("  * SSIM 上限是估计值：在合成数据上比真实值偏高 0.001~0.013，真实上限只会更低。")
    print(f"  主评估方式与训练中的验证相同：{protocol_text(cfg)}。")
    ds_cache, cache = {}, {}

    def dataset(name):
        if name not in ds_cache:
            ds_cache[name] = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], groups[name], mode=name,
                                         patch_size=0, in_ch=cfg['in_ch'],
                                         strict_pairing=cfg['strict_pairing'], hu_range=hu_bounds(cfg))
            if len(ds_cache[name]) == 0:
                raise RuntimeError(f"{name} 集合为空，请检查 ldct_root / ndct_root（用 --set 指定）")
        return ds_cache[name]

    def rows_for(name, idxs):
        ds = dataset(name)
        out, t0 = [], time.time()
        for n, i in enumerate(idxs):
            if (name, i) not in cache:
                ld_paths, nd_path, pid, _ = ds.samples[i]
                row = _ceiling_slice(np.squeeze(np.load(ld_paths[len(ld_paths) // 2])),
                                     np.squeeze(np.load(nd_path)), r, cfg)
                cache[(name, i)] = dict(split=name, patient=pid, slice_index=i, **row)
            out.append(cache[(name, i)])
            if (n + 1) % 200 == 0:
                print(f"  ... {name} {n + 1}/{len(idxs)}（{time.time() - t0:.0f} 秒）")
        return out

    names = ['val', 'test'] if split == 'all' else [split]
    for name in names:
        idxs = list(range(0, len(dataset(name)), max(1, int(subsample))))
        title = f"{'验证集' if name == 'val' else '测试集'} {groups[name]}，{len(idxs)} 张切片"
        _report_ceiling(title, rows_for(name, idxs), gain, cfg)

    for path in csv_paths or []:
        recs = _read_slice_csv(path)
        pats = {x[1] for x in recs}
        name = 'val' if pats <= set(val_p) else 'test' if pats <= set(test_p) else None
        if name is None:
            raise ValueError(f"{path} 里的患者 {sorted(pats)} 不全属于当前的验证集 {val_p} 或测试集 {test_p}")
        ds = dataset(name)
        for i, p, *_ in recs:
            if i >= len(ds) or ds.samples[i][2] != p:
                raise ValueError(f"{path}: slice_index={i}（{p}）与当前数据对不上，"
                                 f"可能是数据目录或患者划分与生成这个 CSV 时不同")
        rows = rows_for(name, [x[0] for x in recs])
        _report_ceiling(f"{os.path.basename(path)}，{len(recs)} 张切片", rows, gain, cfg,
                        model=([x[2] for x in recs], [x[3] for x in recs], [x[4] for x in recs]))

    if cache:
        out = os.path.abspath('ceiling_per_slice.csv')
        keys = list(next(iter(cache.values())))
        with open(out, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys, restval='')
            writer.writeheader()
            for k in sorted(cache, key=lambda t: (t[0] != 'val', t[1])):
                writer.writerow(cache[k])
        print(f"\n逐切片数据已写入: {out}")


# =============================================================================
# E3：不训练，按指定的评估方式重新评估一个已有运行的模型
#   python hct_final.py --evaluate <运行目录> [--weights ema|raw|swa|best|init] --set "eval_range=(-1024, 3072)"
# =============================================================================
def _range_tag(lo, hi):
    return f"hu{lo:g}_{hi:g}"


def evaluate_run(run_path, sets=(), weights=None):
    """网络结构、hu_range 和患者划分取自该运行的配置记录（last.pth）；数据路径、eval_range、test_tta
    等用 --set 指定。默认评估 result.json 里选中的模型（运行没结束时用 last.pth 里的 EMA）。
    验证集不用 TTA，测试集按 test_tta；运行没结束时只评估验证集。结果写到 {运行目录}/eval_<评估范围>/。"""
    run = run_path if os.path.isdir(run_path) else os.path.dirname(os.path.abspath(run_path))
    last = os.path.join(run, 'last.pth')
    if not os.path.exists(last):
        raise FileNotFoundError(f"{last} 不存在（--evaluate 需要一个 V6 的运行目录）")
    ck = _torch_load_cpu(last)
    fp = ck.get('fingerprint')
    if fp is None:
        raise RuntimeError(f"{last} 不是 V6 的 checkpoint（缺少配置记录）")
    cfg = apply_overrides(CFG, sets=sets)
    for k in INIT_ARCH_KEYS:                    # 网络结构必须与训练时一致
        if k in fp:
            cfg[k] = tuple(fp[k]) if isinstance(fp[k], list) else fp[k]
    cfg['hu_range'] = tuple(fp.get('hu_range', LEGACY_FINGERPRINT_DEFAULTS['hu_range']))
    split = fp.get('split') or {}
    if split.get('val') and split.get('test'):  # 用训练时的划分，避免评估到训练过的患者
        cfg['val_patients'], cfg['test_patients'] = list(split['val']), list(split['test'])
    validate_cfg(cfg)

    res_path = os.path.join(run, 'result.json')
    finished = os.path.exists(res_path)
    if weights is None:
        weights = json.load(open(res_path, encoding='utf-8'))['source'] if finished else 'ema'
    loaders = {'ema': lambda: ck['ema'], 'raw': lambda: ck['model'],
               'swa': lambda: torch.load(os.path.join(run, 'swa.pth'), map_location='cpu',
                                         weights_only=False)['weights'],
               'best': lambda: torch.load(os.path.join(run, 'best.pth'), map_location='cpu',
                                          weights_only=False)['weights'],
               'init': lambda: torch.load(os.path.join(run, 'init.pth'), map_location='cpu',
                                          weights_only=False)['ema']}
    if weights not in loaders:
        raise ValueError(f"--weights 只能是 {list(loaders)}")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print("  [注意] 没有可用的 GPU，在 CPU 上评估会很慢")
    model = build_model(cfg).to(device)
    model.load_state_dict(loaders[weights]())
    model.eval()
    lo, hi = hu_bounds(cfg)
    elo, ehi = eval_bounds(cfg)
    out_dir = os.path.join(run, f"eval_{_range_tag(elo, ehi)}")
    print(f"\n[--evaluate] {run}  权重={weights}"
          f"{'' if finished else '（运行尚未结束，用 last.pth 的第 ' + str(ck['state']['epoch']) + ' 轮）'}")
    print(f"  网络输入输出 [{lo:g}, {hi:g}] | 评估 {protocol_text(cfg)} | 结果目录 {out_dir}")
    if elo < lo or ehi > hi:
        print(f"  [注意] 评估范围比网络的输出范围宽：参考图里 {lo:g} 以下 / {hi:g} 以上的部分模型输出不到，"
              f"会计入误差（--ceiling 可以估计这部分有多大）")
    ds_kw = dict(in_ch=cfg['in_ch'], strict_pairing=cfg['strict_pairing'], hu_range=(lo, hi))
    val_ds = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], cfg['val_patients'], mode='val',
                         patch_size=0, **ds_kw)
    test_ds = LDCTDataset(cfg['ldct_root'], cfg['ndct_root'], cfg['test_patients'], mode='test',
                          patch_size=0, **ds_kw)
    r_val = evaluate(model, val_ds, device, cfg, out_dir, tag=f'val_{weights}', use_tta=False,
                     method_name=f'V6_{weights}')
    keys = ('psnr', 'ssim', 'mse', 'rmse', 'psnr_std', 'ssim_std', 'rmse_std', 'n')
    r_test = None
    if finished:      # 测试集只用于最终模型；运行没结束时不碰测试集，免得用它做决定
        r_test = evaluate(model, test_ds, device, cfg, out_dir, tag=f'test_{weights}',
                          use_tta=cfg['test_tta'], method_name=f'V6_{weights}')
    summary = {'run': os.path.abspath(run), 'weights': weights, 'finished': finished,
               'epoch': ck['state']['epoch'], 'hu_range': [lo, hi], 'eval_range': [elo, ehi],
               'test_tta': bool(cfg['test_tta']),
               'val': {k: r_val[k] for k in keys},
               'test': {k: r_test[k] for k in keys} if r_test else None,
               'test_per_patient': r_test['per_patient'] if r_test else None}
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    tta = '+TTA' if cfg['test_tta'] else ''
    test_line = (f"  测试集 {cfg['test_patients']}（{weights}{tta}）: PSNR {r_test['psnr']:.2f}  "
                 f"SSIM {r_test['ssim']:.4f}  MSE {r_test['mse']:.2f}  RMSE {r_test['rmse']:.2f}\n" if r_test else
                 "  测试集：运行还没结束，只评估了验证集（测试集留到最终模型确定之后）\n")
    print(f"\n[--evaluate] {protocol_text(cfg)}\n"
          f"  验证集 {cfg['val_patients']}（不用 TTA）: PSNR {r_val['psnr']:.2f}  SSIM {r_val['ssim']:.4f}\n"
          + test_line + f"  结果: {out_dir}")
    return summary


# =============================================================================
# 配置检查 / 命令行
# =============================================================================
def validate_cfg(cfg):
    assert isinstance(cfg['in_ch'], int) and cfg['in_ch'] >= 1 and cfg['in_ch'] % 2 == 1, \
        "in_ch 必须是正奇数"
    assert cfg['csas_pool'] in ('fixed', 'adaptive'), "csas_pool 只能是 'fixed' 或 'adaptive'"
    assert cfg['csg_mode'] in ('local', 'v5'), "csg_mode 只能是 'local' 或 'v5'"
    assert cfg['norm'] in ('ln', 'gn'), "norm 只能是 'ln' 或 'gn'"
    assert cfg['ssim_impl'] in ('skimage', 'ms'), "ssim_impl 只能是 'skimage' 或 'ms'"
    assert cfg['swa_key'] in ('ema', 'model'), "swa_key 只能是 'ema' 或 'model'"
    assert cfg['ft_sched'] in ('swa_cycles', 'warm_restarts'), \
        "ft_sched 只能是 'swa_cycles' 或 'warm_restarts'"
    assert isinstance(cfg['lr_p1_ramp'], bool), "lr_p1_ramp 只能是 True / False"
    assert 0 < cfg['ft_eta_min'] < cfg['ft_lr'], "需要 0 < ft_eta_min < ft_lr"
    assert cfg['epoch_scale'] > 0, "epoch_scale 必须 > 0"
    assert len(cfg['dec_depths']) == 4, "dec_depths 需要 4 个数"
    bsz = cfg['batch_sizes']
    assert isinstance(bsz, dict) and bsz and all(
        int(k) > 0 and isinstance(v, int) and v >= 1 for k, v in bsz.items()), \
        "batch_sizes 必须是 {patch 上限: 正整数 batch} 形式的字典"
    assert isinstance(cfg['grad_accum'], bool), "grad_accum 只能是 True / False"
    for key in ('test_patients', 'val_patients'):
        v = cfg[key]
        assert isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v), \
            f"{key} 必须是非空的患者 ID 列表，例如 ['L506']"
        unknown = [x for x in v if x not in ALL_PATIENTS]
        assert not unknown, f"{key} 中有未知患者 {unknown}，可选：{ALL_PATIENTS}"
        assert len(set(v)) == len(v), f"{key} 中有重复的患者"
    overlap = set(cfg['test_patients']) & set(cfg['val_patients'])
    assert not overlap, f"测试集和验证集不能有相同的患者：{sorted(overlap)}"
    assert make_split(cfg)[0], "训练集为空：测试集 + 验证集占用了所有患者"
    for name in ('loss_main', 'loss_ft'):
        w = cfg[name]
        assert set(w) == set(LOSS_KEYS), f"{name} 必须正好包含 {LOSS_KEYS}"
        assert any(v > 0 for v in w.values()), f"{name} 的权重不能全为 0"
    win = cfg['perc_window']
    assert win is None or (isinstance(win, (tuple, list)) and len(win) == 2
                           and float(win[0]) < float(win[1])), \
        "perc_window 必须是 None 或 (lo, hi)，且 lo < hi"
    assert cfg['perc_norm'] in ('lpips', 'mse'), "perc_norm 只能是 'lpips' 或 'mse'"
    layers = cfg['perc_layers']
    assert (isinstance(layers, (tuple, list)) and layers and len(set(layers)) == len(layers)
            and all(l in PERC_LAYER_ORDER for l in layers)), \
        f"perc_layers 必须是 {PERC_LAYER_ORDER} 中不重复的若干项"
    assert isinstance(cfg['perc_weights'], str) and cfg['perc_weights'], \
        "perc_weights 必须是 'imagenet_v1' 或本地 .pth 文件路径"
    share = cfg['perc_share']
    assert share is None or (isinstance(share, (int, float)) and 0 < share < 1), \
        "perc_share 必须是 None 或 0~1 之间的小数（例如 0.1 表示 10%）"
    for key in ('hu_range', 'eval_range'):
        v = cfg[key]
        if key == 'eval_range' and v is None:
            continue
        assert (isinstance(v, (tuple, list)) and len(v) == 2
                and all(isinstance(x, (int, float)) for x in v) and float(v[0]) < float(v[1])), \
            f"{key} 必须是 (lo, hi) 两个数且 lo < hi，例如 (-1024, 3072)"
    assert cfg['max_patch'] in (256, 320), "max_patch 只能是 256 或 320"
    for key in ('main_epochs', 'ft_epochs'):
        assert isinstance(cfg[key], int) and cfg[key] >= 1, f"{key} 必须是正整数"
    init = cfg['init_from']
    assert init is None or (isinstance(init, str) and init.strip()), \
        "init_from 必须是 None 或 checkpoint 路径（运行目录 / last.pth / best.pth / swa.pth）"


def apply_overrides(cfg, sets=(), tag=None, epoch_scale=None):
    cfg = deepcopy(cfg)
    if tag:
        cfg['run_tag'] = tag
    if epoch_scale is not None:
        cfg['epoch_scale'] = float(epoch_scale)
    for item in sets:
        if '=' not in item:
            raise ValueError(f"--set 需要 KEY=VALUE 格式：{item}")
        key, val = item.split('=', 1)
        key, val = key.strip(), val.strip()
        try:
            value = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            value = val
        target, parts = cfg, key.split('.')
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise KeyError(f"未知配置项：{key}")
            target = target[part]
        if parts[-1] not in target:
            raise KeyError(f"未知配置项：{key}")
        target[parts[-1]] = value
    validate_cfg(cfg)
    return cfg


def schedule_cost(cfg, sch):
    """T13：各阶段的计算量（每轮对每张切片裁一个 patch，计算量 ∝ patch 面积）→ {阶段: 像素量}"""
    cost = {}
    for e in range(1, sch['total'] + 1):
        ps = epoch_patch_size(e, cfg, sch)
        key = 'fine-tune' if e > sch['ft_start'] else f'{ps}²'
        cost[key] = cost.get(key, 0) + ps * ps
    return cost


def print_config(cfg, sch):
    print(f"\n运行标签: {cfg['run_tag']}   checkpoint: {cfg['ckpt_root']}")
    if sch['ft_start'] == 0:
        print(f"进度表: 只做 fine-tune，共 {sch['total']} 轮 | 验证间隔 {sch['val_ft']} | 存档间隔 {sch['save']}")
        print(f"初始权重（T14）: {cfg['init_from']}")
    else:
        switches = f"{sch['p1']}/{sch['p2']}" + (f"/{sch['p3']}" if sch['p3'] < sch['ft_start']
                                                 else "（不训练 320）")
        print(f"进度表: 共 {sch['total']} 轮 | warmup {sch['warmup']} | patch 切换 {switches} | "
              f"fine-tune 从 {sch['ft_start'] + 1} 轮开始 | "
              f"验证间隔 {sch['val_main']}（fine-tune {sch['val_ft']}）| 存档间隔 {sch['save']}")
        want = max(1, int(math.floor(cfg['main_epochs'] * float(cfg['epoch_scale']) + 0.5)))
        if sch['ft_start'] != want:
            print(f"  [注意] main_epochs={cfg['main_epochs']} 放不下各个 patch 阶段，主训练延长到 {sch['ft_start']} 轮")
    lo, hi = hu_bounds(cfg)
    print(f"HU 范围（E1/E2）: 网络输入输出 [{lo:g}, {hi:g}] | 评估 {protocol_text(cfg)}")
    anc = hu_anchor(cfg)
    print("按 HU 固定（E4）: 强度增强 " +
          (f"±5% 缩放，中心 {anc['aug_center_hu']:g} HU" if anc['aug_center_hu'] is not None else "关闭") +
          (f" | Charbonnier eps {anc['charb_eps_hu']:g} HU" if anc['charb_eps_hu'] is not None else "") +
          "（与 V5 在 HU 上一致）")
    cost = schedule_cost(cfg, sch)
    v5 = dict(cfg, max_patch=320, main_epochs=300, ft_epochs=100, init_from=None)
    v5_total = sum(schedule_cost(v5, make_schedule(v5)).values())
    total = sum(cost.values())
    print("计算量（按像素量）: " + " | ".join(f"{k} {v / total:.0%}" for k, v in cost.items()) +
          f"   合计约为 V5 进度表的 {total / v5_total:.0%}")
    bs_info = []
    for ps in sorted({epoch_patch_size(e, cfg, sch) for e in range(1, sch['total'] + 1)}):
        bs = get_batch_size(ps, cfg)
        acc = get_accum_steps(ps, bs, cfg)
        bs_info.append(f"{ps}²: {bs}×{acc}={bs * acc}")
    print("Batch（micro-batch × 累积 = 等效）: " + " | ".join(bs_info) +
          ("" if cfg['grad_accum'] else "   [未开启梯度累积]"))
    print_lr_plan(cfg, sch)
    tr, va, te = make_split(cfg)
    print(f"患者划分（{len(tr)}/{len(va)}/{len(te)}）: 训练 {tr} | 验证 {va} | 测试 {te}")
    print("与 V5 的差异:")
    use_perc = uses_perceptual(cfg)
    for k, v5 in V5_COMPAT.items():
        if k in PERC_KEYS and not use_perc:
            continue
        mark = '  ' if cfg[k] == v5 else '* '
        print(f"  {mark}{k:<16} 当前={cfg[k]!r:<40} V5={v5!r}")
    if use_perc:
        stages = '、'.join(n for n, k in (('主训练', 'loss_main'), ('fine-tune', 'loss_ft'))
                          if cfg[k]['lp'] > 0)
        if cfg['perc_share'] is not None:
            mode = f"lp 自动校准，目标占总损失 {cfg['perc_share']:.0%}"
        else:
            mode = f"lp 固定：主训练 {cfg['loss_main']['lp']}，fine-tune {cfg['loss_ft']['lp']}"
        print(f"感知损失: 启用于{stages}阶段（{mode}）  window={cfg['perc_window']}  "
              f"norm={cfg['perc_norm']}  layers={tuple(cfg['perc_layers'])}  "
              f"weights={cfg['perc_weights']}")
    else:
        print("感知损失: 未启用（lp=0，不加载 ResNet50）")
    print()


def run(cfg):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = bool(cfg['cudnn_benchmark'])
    sch = make_schedule(cfg)
    print_config(cfg, sch)
    train_p, val_p, test_p = make_split(cfg)
    res = train_run(train_p, val_p, test_p, device, cfg)
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summarize_run(cfg, res)


# =============================================================================
# CV1：5 折交叉验证。测试患者固定，其余患者按 cv_folds 轮流做验证集
#   python hct_final.py --cv --tag cv_hu4096 [--fold K ...] [--set ...]
#   python hct_final.py --cv-summary --tag cv_hu4096
# =============================================================================
def check_cv_folds(cfg):
    folds = cfg['cv_folds']
    test = set(cfg['test_patients'])
    pool = [p for p in ALL_PATIENTS if p not in test]
    if not (isinstance(folds, (list, tuple)) and len(folds) >= 2):
        raise ValueError("cv_folds 至少要有 2 折，例如 [['L067','L096'], ['L109','L143'], ...]")
    for k, f in enumerate(folds, 1):
        if not (isinstance(f, (list, tuple)) and f and all(isinstance(x, str) for x in f)):
            raise ValueError(f"cv_folds 第 {k} 折必须是非空的患者 ID 列表")
        unknown = [x for x in f if x not in ALL_PATIENTS]
        if unknown:
            raise ValueError(f"cv_folds 第 {k} 折有未知患者 {unknown}，可选：{ALL_PATIENTS}")
        if len(set(f)) != len(f):
            raise ValueError(f"cv_folds 第 {k} 折有重复的患者：{f}")
        if set(f) & test:
            raise ValueError(f"cv_folds 第 {k} 折的验证患者 {sorted(set(f) & test)} 是测试患者")
    if len({tuple(sorted(f)) for f in folds}) != len(folds):
        raise ValueError("cv_folds 里有完全相同的两折")
    missing = [p for p in pool if not any(p in f for f in folds)]
    if missing:
        raise ValueError(f"这些患者没有在任何一折做验证：{missing}（每个非测试患者至少验证一次）")


def cv_fold_cfgs(cfg):
    """每折一个独立的运行：run_tag = {tag}_fold{k}，val_patients = 第 k 折，训练集 = 其余非测试患者"""
    check_cv_folds(cfg)
    out = []
    for k, val in enumerate(cfg['cv_folds'], 1):
        c = deepcopy(cfg)
        c['run_tag'] = f"{cfg['run_tag']}_fold{k}"
        c['val_patients'] = list(val)
        validate_cfg(c)
        out.append(c)
    return out


def print_cv_plan(cfg, fold_cfgs, folds):
    print(f"\n5 折交叉验证（CV1）: {cfg['run_tag']}  |  测试患者固定 {list(cfg['test_patients'])}，"
          f"不参与任何一折的训练和选模型")
    for k, c in enumerate(fold_cfgs, 1):
        tr, va, _ = make_split(c)
        mark = '' if k in folds else '   （这次不跑）'
        print(f"  fold{k}: 验证 {va} | 训练 {tr}{mark}")
    counts = {p: sum(p in c['val_patients'] for c in fold_cfgs)
              for p in ALL_PATIENTS if p not in cfg['test_patients']}
    rep = [p for p, n in counts.items() if n > 1]
    if rep:
        print(f"  注意：{rep} 在不止一折里做验证（9 人分 5 折、每折 2 人时必然有 1 人重复）")


def run_cv(cfg, folds=None):
    fold_cfgs = cv_fold_cfgs(cfg)
    n = len(fold_cfgs)
    folds = sorted(set(folds)) if folds else list(range(1, n + 1))
    bad = [k for k in folds if not 1 <= k <= n]
    if bad:
        raise SystemExit(f"--fold 只能在 1~{n} 之间：{bad}")
    print_cv_plan(cfg, fold_cfgs, folds)
    for k in folds:
        print(f"\n{'#' * 70}\n#  CV fold {k}/{n}: {fold_cfgs[k - 1]['run_tag']}\n{'#' * 70}")
        run(fold_cfgs[k - 1])
    return summarize_cv(cfg)


def _mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0)


def _atomic_write_text(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    os.replace(tmp, path)


def summarize_cv(cfg):
    """读取各折的 result.json，汇总测试 / 验证指标（Mean ± 样本标准差）。没完成的折列出来，不计入"""
    fold_cfgs = cv_fold_cfgs(cfg)
    tag = cfg['run_tag']
    rows, missing = [], []
    for k, c in enumerate(fold_cfgs, 1):
        path = os.path.join(run_dir(c), 'result.json')
        if not os.path.exists(path):
            missing.append(k)
            continue
        with open(path, encoding='utf-8') as f:
            r = json.load(f)
        if sorted(r['val_patients']) != sorted(c['val_patients']) or \
                sorted(r['test_patients']) != sorted(c['test_patients']):
            raise RuntimeError(f"{path} 的患者划分（验证 {r['val_patients']} / 测试 {r['test_patients']}）"
                               f"与当前 cv_folds 第 {k} 折不一致")
        v = r['val_scores'][r['source']]
        rows.append(dict(fold=k, val_patients=list(r['val_patients']),
                         source=r['source'] + ('+TTA' if r.get('test_tta') else ''),
                         val_psnr=v['psnr'], val_ssim=v['ssim'], val_mse=v['mse'],
                         test_psnr=r['psnr'], test_ssim=r['ssim'], test_mse=r['mse'],
                         test_rmse=_rmse_of(r),
                         hu_range=r.get('hu_range'), eval_range=r.get('eval_range')))

    lines = [f"=== {tag}  5 折交叉验证汇总（CV1）===", "",
             f"测试患者（固定，不参与训练和选模型）: {list(cfg['test_patients'])}"]
    evals = {json.dumps(x['eval_range']) for x in rows}
    if len(evals) == 1 and rows and rows[0]['eval_range']:
        lo, hi = rows[0]['eval_range']
        lines.append(f"评估: HU 截断 [{lo:g}, {hi:g}]，data_range={hi - lo:g}，整张切片，逐切片平均"
                     f"（网络输入输出 {rows[0]['hu_range']}）")
    elif len(evals) > 1:
        lines.append("[注意] 各折的评估方式不一致，Mean ± Std 没有意义：" +
                     "; ".join(f"fold{x['fold']} {x['eval_range']}" for x in rows))
    widths = (7, 13, 10, 11, 9, 11, 9, 9)
    head = ('折', '验证患者', '选用', '验证 PSNR', 'SSIM', '测试 PSNR', 'SSIM', 'MSE')
    lines += ["", "".join(_pad(h, w, left=(i < 3)) for i, (h, w) in enumerate(zip(head, widths)))]
    for x in rows:
        cells = (f"fold{x['fold']}", ','.join(x['val_patients']), x['source'],
                 f"{x['val_psnr']:.2f}", f"{x['val_ssim']:.4f}",
                 f"{x['test_psnr']:.2f}", f"{x['test_ssim']:.4f}", f"{x['test_mse']:.2f}")
        lines.append("".join(_pad(s, w, left=(i < 3)) for i, (s, w) in enumerate(zip(cells, widths))))
    summary = {}
    if rows:
        for key in ('test_psnr', 'test_ssim', 'test_mse', 'test_rmse', 'val_psnr', 'val_ssim', 'val_mse'):
            summary[key] = _mean_std([x[key] for x in rows])
        lines += ["", f"Mean ± Std（{len(rows)} 折，样本标准差）:",
                  f"  测试  PSNR {summary['test_psnr'][0]:.2f} ± {summary['test_psnr'][1]:.2f} dB   "
                  f"SSIM {summary['test_ssim'][0]:.4f} ± {summary['test_ssim'][1]:.4f}   "
                  f"MSE {summary['test_mse'][0]:.2f} ± {summary['test_mse'][1]:.2f}   "
                  f"RMSE {summary['test_rmse'][0]:.2f} ± {summary['test_rmse'][1]:.2f} HU",
                  f"  验证  PSNR {summary['val_psnr'][0]:.2f} ± {summary['val_psnr'][1]:.2f} dB   "
                  f"SSIM {summary['val_ssim'][0]:.4f} ± {summary['val_ssim'][1]:.4f}   "
                  f"MSE {summary['val_mse'][0]:.2f} ± {summary['val_mse'][1]:.2f}",
                  "",
                  "说明：各折在同一个测试患者上评估，测试指标的 Std 反映的是换训练 / 验证患者带来的波动，",
                  "      不是测试集的抽样误差。验证指标是各折在自己的验证患者上的结果（不用 TTA），",
                  "      各折的验证患者不同，彼此不能直接比较。"]
    if missing:
        lines += ["", f"未完成的折（不计入）: {', '.join(f'fold{k}' for k in missing)}"]
    text = "\n".join(lines)
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)

    os.makedirs(cfg['ckpt_root'], exist_ok=True)
    base = os.path.join(cfg['ckpt_root'], f"{tag}_cv_summary")
    _atomic_write_text(base + '.txt', text + "\n")
    _atomic_write_text(base + '.json', json.dumps(
        {'folds': rows, 'mean_std': summary, 'missing_folds': missing,
         'test_patients': list(cfg['test_patients']), 'cv_folds': [list(f) for f in cfg['cv_folds']]},
        ensure_ascii=False, indent=2))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['fold', 'val_patients', 'source', 'val_psnr', 'val_ssim', 'val_mse',
                     'test_psnr', 'test_ssim', 'test_mse'])
    for x in rows:
        writer.writerow([x['fold'], ' '.join(x['val_patients']), x['source'], x['val_psnr'], x['val_ssim'],
                         x['val_mse'], x['test_psnr'], x['test_ssim'], x['test_mse']])
    _atomic_write_text(base + '.csv', buf.getvalue())
    print(f"\n交叉验证汇总已保存至: {base}.txt / .json / .csv")
    return {'folds': rows, 'mean_std': summary, 'missing_folds': missing}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='LDCT 去噪 V6（7 训练 / 2 验证 / 1 测试）')
    ap.add_argument('--tag', default=None, help="覆盖 run_tag（改了配置就必须换 tag）")
    ap.add_argument('--epoch-scale', type=float, default=None,
                    help="所有 epoch 边界的缩放系数，例如 0.375 → 共 150 轮")
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help="覆盖 CFG 中的任意项，可重复；嵌套项用点号，例如 --set loss_main.ls=0.3")
    ap.add_argument('--loss-shares', nargs='+', metavar='PATH', default=None,
                    help="不训练，只计算 V5 训练时各损失项占总损失的比例。PATH 可以是 V5 的折目录"
                         "（如 v102s_5fold_fold0）、V5 的 checkpoint (.pth) 或训练日志，可以给多个")
    ap.add_argument('--loss-weights', default=None, metavar='lc=1,ls=0.8,...',
                    help="配合 --loss-shares：V5 主训练阶段的损失权重（只需写与默认值不同的项）。"
                         "默认 lc=1.0,ls=0.8,lp=0.05,lf=0.1,lw=0.2,ln=0.4,le=0.2")
    ap.add_argument('--ceiling', action='store_true',
                    help="C1：不训练、不需要 GPU，计算当前评估方式下的理论上限（LDCT 输入 PSNR + 6.02 dB）、"
                         "SSIM 上限估计，以及 LDCT 输入在其他常见评估方式下的指标。数据路径用 --set 指定")
    ap.add_argument('--csv', nargs='+', default=None, metavar='CSV',
                    help="配合 --ceiling：evaluate() 输出的逐切片 CSV（例如 val_ep200_ema_V6_ema_per_slice.csv），"
                         "在同一批切片上和上限对照")
    ap.add_argument('--split', choices=('val', 'test', 'all'), default='all',
                    help="配合 --ceiling：统计验证集、测试集或两者（默认）")
    ap.add_argument('--subsample', type=int, default=1,
                    help="配合 --ceiling：每 N 张切片取 1 张（默认 1 = 全部）")
    ap.add_argument('--dose', type=float, default=0.25,
                    help="配合 --ceiling：LD 相对 FD 的剂量比例（Mayo 2016 的 quarter dose = 0.25）")
    ap.add_argument('--evaluate', default=None, metavar='RUN_DIR',
                    help="E3：不训练，按当前的评估设置（eval_range、test_tta 等）重新评估一个已有运行的模型。"
                         "网络结构、hu_range 和患者划分取自该运行；数据路径用 --set 指定")
    ap.add_argument('--weights', default=None, choices=('ema', 'raw', 'swa', 'best', 'init'),
                    help="配合 --evaluate：评估哪组权重（默认 = result.json 里选中的；运行没结束时用 EMA）")
    ap.add_argument('--cv', action='store_true',
                    help="CV1：5 折交叉验证。测试患者固定，其余患者按 cv_folds 轮流做验证（每折 2 验证 / 7 训练）。"
                         "每折的运行目录为 {tag}_fold1 … {tag}_fold5，各自续训；跑完后汇总 Mean ± Std")
    ap.add_argument('--fold', type=int, nargs='+', default=None, metavar='K',
                    help="配合 --cv：只跑这些折（从 1 开始），例如 --fold 3。多张卡时每张卡跑一折")
    ap.add_argument('--cv-summary', action='store_true',
                    help="CV1：不训练，只汇总 {tag}_fold* 里已完成的折")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.loss_shares:
        analyze_loss_shares(args.loss_shares, args.loss_weights)
        return None
    if args.csv and not args.ceiling:
        raise SystemExit("--csv 需要和 --ceiling 一起使用")
    if args.weights and not args.evaluate:
        raise SystemExit("--weights 需要和 --evaluate 一起使用")
    if args.fold and not args.cv:
        raise SystemExit("--fold 需要和 --cv 一起使用")
    if (args.cv or args.cv_summary) and (args.evaluate or args.ceiling):
        raise SystemExit("--cv / --cv-summary 不能和 --evaluate / --ceiling 一起使用")
    if args.cv_summary:
        cfg = apply_overrides(CFG, sets=args.set, tag=args.tag, epoch_scale=args.epoch_scale)
        return summarize_cv(cfg)
    if args.evaluate:
        return evaluate_run(args.evaluate, args.set, args.weights)
    if args.ceiling:
        if not 0 < args.dose < 1:
            raise SystemExit("--dose 必须在 0 和 1 之间（例如 0.25）")
        cfg = apply_overrides(CFG, sets=args.set, tag=args.tag, epoch_scale=args.epoch_scale)
        analyze_ceiling(cfg, args.csv, args.split, args.subsample, args.dose)
        return None
    cfg = apply_overrides(CFG, sets=args.set, tag=args.tag, epoch_scale=args.epoch_scale)
    if not torch.cuda.is_available() and os.environ.get('LDCT_ALLOW_CPU') != '1':
        raise SystemExit("未检测到 CUDA 设备，请确认环境配置"
                         "（调试时可设置环境变量 LDCT_ALLOW_CPU=1 在 CPU 上运行）")
    if args.cv:
        return run_cv(cfg, args.fold)
    return run(cfg)


if __name__ == '__main__':
    main()