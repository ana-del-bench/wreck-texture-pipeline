import numpy as np
import numpy.linalg as la
import skimage.io as io
import skimage.color as col
import matplotlib.pyplot as plt
import cv2 as cv
import helper as hlp

# ---------- settings ----------
PAINTING = "paintings/KailuaPortBow.jpg"
MASK_FILE = "masks/kailua.npy"
K = 5
L_WEIGHT = 0.5
#SHIP_POINTS = np.array([[385, 1063], [440, 1026], [561, 1016], [814, 948], [1061, 902], [1379, 856], [1452, 750], [1541, 740], [1560, 659], [1731, 636], [1849, 678], [1882, 688], [2279, 623], [2375, 658], [2399, 605], [2487, 623], [2487, 655], [2654, 679], [2736, 711], [2717, 810], [2653, 888], [2565, 947], [2444, 1016], [2284, 1089], [2112, 1158], [1843, 1243], [1475, 1336], [1146, 1374], [791, 1456], [677, 1260], [562, 1172], [390, 1093]])
SMOOTH_CUTOFF = 5
SPOTS_CUTOFF = 0.37     #compares edge cover
STREAKS_CUTOFF = 0.33   #compares coherence

# ---------- functions ----------
def gray_world(img): 
    means = np.mean(img, axis=(0, 1))

    target = np.mean(means)
    scales = target/means

    corrected = img * scales
    corrected = np.clip(corrected, 0, 255)
    corrected = corrected.astype(np.uint8)
    
    return corrected

def make_mask(img, points): 
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv.fillPoly(mask, [points], 255)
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
    if bottom == 0:
        return 0

    return top / bottom

def edge_cover(patch): 
    Ix, Iy = hlp.get_gradients(patch)
    mag = np.hypot(Ix, Iy)
    cutoff = np.percentile(mag, 99) / 4
    return np.mean(mag > cutoff)

def classify(patch):
    Ix, Iy = hlp.get_gradients(patch)
    strength = np.mean(np.hypot(Ix, Iy))

    if strength < SMOOTH_CUTOFF:
        return "smooth"
    elif coherence(patch) > STREAKS_CUTOFF:
        return "streaks"
    elif edge_cover(patch) > SPOTS_CUTOFF:
        return "blotches"
    else:
        return "spots"
    

# ---------- main ----------
img = hlp.load_painting(PAINTING)

points = hlp.pick_points(img, MASK_FILE, redo=False)
mask = make_mask(img, points)

hlp.show_and_save(mask, "Mask", "kailua_new_mask.png", cmap="gray")

corrected = gray_world(img)
zones = segment(img, mask)

# water = img[50:250, 1500:2500]
# hull = img[1100:1200, 900:1200]

# print("water: ", np.mean(water, axis=(0, 1)))
# print("hull: ", np.mean(hull, axis=(0, 1)))


hull = img[1110:1260, 900:1200]
deck = img[990:1020, 650:810]

print("hull:", coherence(hull))
print("deck:", coherence(deck))
print("hull edge cover:", edge_cover(hull))

tests = hlp.pick_patches(img, 8)

#tests = [((1143, 1377, 711, 901), 'blotches'), ((738, 807, 1703, 1854), 'blotches'), ((1268, 1415, 2474, 2752), 'streaks'), ((1522, 1643, 1141, 1455), 'streaks'), ((372, 686, 1117, 1147), 'spots'), ((872, 903, 2386, 2507), 'spots'), ((661, 708, 2371, 2528), 'smooth'), ((111, 247, 1451, 1753), 'smooth')]

boxed = img.copy()
correct = 0

for (top, bottom, left, right), mine in tests:
    patch = img[top:bottom, left:right]
    result = classify(patch)
    # print("me:", mine, "| code:", result, "| coherence:", round(coherence(patch), 2))
    Ix, Iy = hlp.get_gradients(patch)
    strength = np.mean(np.hypot(Ix, Iy))
    print(mine, "|", result, "| coh:", round(coherence(patch), 2),
      "| cover:", round(edge_cover(patch), 2), "| strength:", round(strength, 1))

    if result == mine:
        correct += 1

    cv.rectangle(boxed, (left, top), (right, bottom), (255, 0, 0), 8)
    cv.putText(boxed, result, (left, top - 15), cv.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 4)

print(correct, "out of", len(tests))
hlp.show_and_save(boxed, "Classified patches", "miki_05_patches_tuned.png")

hull = img[1110:1260, 900:1200]
deck = img[990:1020, 650:810]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(hull)
plt.title(f"Hull: coherence {coherence(hull):.2f}")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(deck)
plt.title(f"Deck: coherence {coherence(deck):.2f}")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/miki_06_coherence.png", dpi=200)
plt.show()

corrected = gray_world(img)
io.imsave("outputs/miki_01_grayworld_full.png", corrected)