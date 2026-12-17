import numpy as np
import numpy.linalg as la
import skimage.io as io
import skimage.color as col
import matplotlib.pyplot as plt
import cv2 as cv
import helper as hlp

# ---------- settings ----------
PAINTING = "paintings/KailuaPortBow.jpg"
K = 5
L_WEIGHT = 0.5
SHIP_POINTS = np.array([[385, 1063], [440, 1026], [561, 1016], [814, 948], [1061, 902], [1379, 856], [1452, 750], [1541, 740], [1560, 659], [1731, 636], [1849, 678], [1882, 688], [2279, 623], [2375, 658], [2399, 605], [2487, 623], [2487, 655], [2654, 679], [2736, 711], [2717, 810], [2653, 888], [2565, 947], [2444, 1016], [2284, 1089], [2112, 1158], [1843, 1243], [1475, 1336], [1146, 1374], [791, 1456], [677, 1260], [562, 1172], [390, 1093]])


# ---------- functions ----------
def gray_world(img): 
    means = np.mean(img, axis=(0, 1))

    target = np.mean(means)
    scales = target/means

    corrected = img * scales
    corrected = np.clip(corrected, 0, 255)
    corrected = corrected.astype(np.uint8)
    
    return corrected

def make_mask(img): 
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv.fillPoly(mask, [SHIP_POINTS], 255)
    return mask

def segment(img, mask): 
    smooth = cv.medianBlur(img, 15)
    lab = col.rgb2lab(smooth)
    lab[:, :, 0] *= L_WEIGHT

    pixels = lab[mask == 255].astype(np.float32)

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    compactness, labels, centers = cv.kmeans(pixels, K, None, criteria, 3, cv.KMEANS_PP_CENTERS)

    zones = np.zeros(mask.shape)
    zones[mask == 255] = labels.flatten() + 1

    return zones

def coherence(patch):
    Ix, Iy = hlp.get_gradients(patch)

    Jxx = np.mean(Ix**2)
    Jyy = np.mean(Iy**2)
    Jxy = np.mean(Ix * Iy)

    top = np.sqrt((Jxx - Jyy)**2 + (4 * (Jxy**2)))
    bottom = Jxx + Jyy

    return top / bottom

def edge_cover(patch): 
    pass

# ---------- main ----------
img = hlp.load_painting(PAINTING)
mask = make_mask(img)

corrected = gray_world(img)
zones = segment(img, mask)

# water = img[50:250, 1500:2500]
# hull = img[1100:1200, 900:1200]

# print("water: ", np.mean(water, axis=(0, 1)))
# print("hull: ", np.mean(hull, axis=(0, 1)))


hull = img[1110:1260, 900:1200]
deck = img[990:1040, 650:850]

print("hull:", coherence(hull))
print("deck:", coherence(deck))