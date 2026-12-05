import numpy as np
import matplotlib.pyplot as plt

x = np.load(r"C:\Users\JIANG\Desktop\cv_4096\dataset\QDL506\L506_QD_1_1.CT.0004.0094.2015.12.22.20.46.00.71702.358798712.npy")

plt.imshow(x, cmap="gray", vmin=-160, vmax=240)  # 软组织窗
plt.axis("off")
plt.show()