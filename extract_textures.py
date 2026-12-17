import numpy as np
import numpy.linalg as la
import skimage.io as io
import skimage.color as col
import matplotlib.pyplot as plt
import cv2 as cv
import helper as hlp

img = io.imread("paintings/KailuaPortBow.jpg")
img = img[:, :, :3]

print(img.shape)

means = np.mean(img, axis=(0, 1))
print(means)

target = np.mean(means)
scales = target/means
print(scales)

corrected = img * scales
corrected = np.clip(corrected, 0, 255)
corrected = corrected.astype(np.uint8)

print(np.mean(corrected, axis=(0, 1)))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("original")
          
plt.subplot(1, 2, 2)
plt.imshow(corrected)
plt.title("gray-world")

plt.show()

water = img[50:250, 1500:2500]
hull = img[1100:1200, 900:1200]

print("water: ", np.mean(water, axis=(0, 1)))
print("hull: ", np.mean(hull, axis=(0, 1)))

plt.imshow(hull)
plt.show()