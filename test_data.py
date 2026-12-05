import numpy as np, glob
from scipy.ndimage import uniform_filter

def local_std(img, k=7):
    m = uniform_filter(img, k); m2 = uniform_filter(img**2, k)
    return np.sqrt(np.clip(m2 - m**2, 0, None))

sig = []
for p in sorted(glob.glob("dataset/FD301mm/L067/*.npy"))[::20]:
    hu = np.load(p).astype(np.float32)
    s = local_std(hu)
    mask = (hu > -100) & (hu < 200)          # 软组织
    sig.append(np.percentile(s[mask], 10))   # 取平坦区域
sigma = np.median(sig)
print(f"FD 噪声 ≈ {sigma:.1f} HU → 参考上限 PSNR ≈ {20*np.log10(2500/sigma):.1f} dB")