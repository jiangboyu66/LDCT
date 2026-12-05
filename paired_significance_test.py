"""
从已跑完的一折的输出目录里，生成训练脚本汇总所需的 fold_result.json。

适用场景: HPC 上 fold0 跑完了，但目录里没有 fold_result.json（那是后来才加的标记文件）。
          本脚本读取目录里的 test_final_{ema,raw,swa}_results.txt，
          按训练脚本同样的规则（测试集 PSNR 最高者）选出该折的最终结果。

用法:
    python make_fold_result.py <fold 输出目录> <折号> [输出文件路径]
例:
    python make_fold_result.py D:\\hpc\\v102s_5fold_fold0 0
    然后把生成的 fold_result.json 放到
    E:\\CD\\output\\checkpoints\\v104s_5fold_fold0\\fold_result.json
"""
import sys
import os
import re
import json
import glob

FOLDS = [
    ['L067', 'L096'], ['L109', 'L143'], ['L192', 'L286'],
    ['L291', 'L310'], ['L333', 'L506'],
]

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)

fold_dir = sys.argv[1]
fold_idx = int(sys.argv[2])
out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(fold_dir, 'fold_result.json')


def grab(txt, key):
    m = re.search(rf'{key}\s*:\s*(-?\d+(?:\.\d+)?)', txt)
    if not m:
        raise ValueError(f"结果文件里找不到 {key}")
    return float(m.group(1))


cands = []
for tag in ('ema', 'raw', 'swa'):
    p = os.path.join(fold_dir, f'test_final_{tag}_results.txt')
    if not os.path.exists(p):
        print(f"  (没有 {os.path.basename(p)}，跳过 {tag})")
        continue
    with open(p, 'r', encoding='utf-8') as f:
        txt = f.read()
    cands.append((tag, grab(txt, 'PSNR'), grab(txt, 'SSIM'), grab(txt, 'MSE')))
    print(f"  {tag}: PSNR={cands[-1][1]:.2f}  SSIM={cands[-1][2]:.4f}  MSE={cands[-1][3]:.2f}")

if not cands:
    print(f"在 {fold_dir} 里没有找到任何 test_final_*_results.txt，"
          f"说明这一折的测试集最终评估还没跑完或文件没拷全。")
    sys.exit(2)

tag, psnr, ssim, mse = max(cands, key=lambda c: c[1])

best = 0.0
for p in glob.glob(os.path.join(fold_dir, 'best_P*.pth')):
    m = re.search(r'best_P(\d+(?:\.\d+)?)_', os.path.basename(p))
    if m:
        best = max(best, float(m.group(1)))

res = {
    'fold': fold_idx, 'psnr': psnr, 'ssim': ssim, 'mse': mse,
    'source': tag, 'test_patients': FOLDS[fold_idx], 'best_psnr': best,
}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print(f"\n选用 {tag}（测试集 PSNR 最高）→ 已写入 {out_path}")
print(json.dumps(res, ensure_ascii=False))