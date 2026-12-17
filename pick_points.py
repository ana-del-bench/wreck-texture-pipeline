import numpy as np
import skimage.io as io
import matplotlib.pyplot as plt

img = io.imread("paintings/KailuaPortBow.jpg")

plt.imshow(img)
points = plt.ginput(n=-1, timeout=0)    #click points, press enter to confirm
plt.close()

print(np.round(points).astype(int).tolist())