import numpy as np

arr = np.load(
    "C:\\Users\\JIANG\\Desktop\\dataset\\FD301mm\\L067\\L067_FD_1_1.CT.0001.0002.2015.12.22.18.09.40.840353.358074243.npy")
print(arr.min(), arr.max(), arr.mean())