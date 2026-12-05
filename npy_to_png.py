import numpy as np
from PIL import Image

def to_uint8(x, lo=-160, hi=240):
    x = np.clip(x, lo, hi)
    return ((x - lo) / (hi - lo) * 255).astype(np.uint8)

x = np.load(r"C:\Users\JIANG\Desktop\cv_4096\dataset\FDL506\L506_FD_1_1.CT.0002.0094.2015.12.22.20.19.52.894480.358592046.npy")
Image.fromarray(to_uint8(x)).save("slice.png")