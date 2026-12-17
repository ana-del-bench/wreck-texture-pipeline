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

# plt.show()

water = img[50:250, 1500:2500]
hull = img[1100:1200, 900:1200]

print("water: ", np.mean(water, axis=(0, 1)))
print("hull: ", np.mean(hull, axis=(0, 1)))

# plt.imshow(hull)
# plt.show()

points = np.array([[385, 1063], [440, 1026], [561, 1016], [814, 948], [1061, 902], [1379, 856], [1452, 750], [1541, 740], [1560, 659], [1731, 636], [1849, 678], [1882, 688], [2279, 623], [2375, 658], [2399, 605], [2487, 623], [2487, 655], [2654, 679], [2736, 711], [2717, 810], [2653, 888], [2565, 947], [2444, 1016], [2284, 1089], [2112, 1158], [1843, 1243], [1475, 1336], [1146, 1374], [791, 1456], [677, 1260], [562, 1172], [390, 1093]])

mask = np.zeros(img.shape[:2], dtype=np.uint8)
cv.fillPoly(mask, [points], 255)

ship = img.copy()
ship[mask == 0] = 0

# plt.imshow(ship)
# plt.show()

k = 3

smooth = cv.medianBlur(img, 15)
lab = col.rgb2lab(smooth)
lab[:, :, 0] *= 0.5

pixels = lab[mask == 255].astype(np.float32)

criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 0.5)
density, labels, centers = cv.kmeans(pixels, k, None, criteria, 3, cv.KMEANS_PP_CENTERS)

zones = np.zeros(mask.shape)
zones[mask == 255] = labels.flatten() + 1

plt.figure()
plt.imshow(zones, cmap="tab10")
plt.show()