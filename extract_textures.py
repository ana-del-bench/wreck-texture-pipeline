import numpy as np
import numpy.linalg as la
import skimage.io as io
import skimage.color as col
import matplotlib.pyplot as plt
import cv2 as cv
import helper as hlp

# ---------- settings ----------
PAINTING = "paintings/KailuaPortBow.jpg"
SCENE_FILE = "masks/KailuaPortBow.npy"
SHIP_FILE = "masks/kailua.npy"

K_SHIP = 4
K_ENV = 2
K_TOTAL = K_SHIP + K_ENV

FEATURE_WEIGHTS = np.array([0.6, 1, 1, 0.8, 0.8])  # L_flat | a | b | energy | coherence
LIGHT_SIGMA = 80     # blur for removing the lighting gradient
TENSOR_SIGMA = 8     # window for local texture (size in pixels)
VOTE_SIZE = 25       # majority-filter window (size in pixels)

SHRINK = 4        # erodes zone edges so the outline doesn't count as pattern (pixels)
MIN_AREA = 5000   # filters out small regions (pixels)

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

def flatten_light(L, mask, sigma=LIGHT_SIGMA):
    m = (mask == 255).astype(np.float64)
    num = cv.GaussianBlur(L * m, (0, 0), sigma)
    den = cv.GaussianBlur(m, (0, 0), sigma)
    return L - num / (den + 1e-6)

def texture_maps(img, sigma=TENSOR_SIGMA):
    Ix, Iy = hlp.get_gradients(img)
    Jxx = cv.GaussianBlur(Ix * Ix, (0, 0), sigma)
    Jyy = cv.GaussianBlur(Iy * Iy, (0, 0), sigma)
    Jxy = cv.GaussianBlur(Ix * Iy, (0, 0), sigma)
    energy = Jxx + Jyy
    coh = np.sqrt((Jxx - Jyy)**2 + 4 * Jxy**2) / (energy + 1e-6)
    return np.log1p(energy), coh

def majority_filter(zones, inside, k, size=VOTE_SIZE):
    votes = np.stack([cv.blur((zones == i).astype(np.float32), (size, size))
                      for i in range(1, k + 1)])
    out = np.zeros_like(zones)
    out[inside] = votes.argmax(0)[inside] + 1
    return out

def segment(img, mask, k):
    inside = mask == 255

    smooth = cv.medianBlur(img, 7)
    lab = col.rgb2lab(smooth)
    L_flat = flatten_light(lab[:, :, 0], mask)
    energy, coh = texture_maps(img)

    feats = np.dstack([L_flat, lab[:, :, 1], lab[:, :, 2], energy, coh])
    X = feats[inside]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    X = (X * FEATURE_WEIGHTS).astype(np.float32)

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    cv.setRNGSeed(0) 
    _, labels, _ = cv.kmeans(X, k, None, criteria, 5, cv.KMEANS_PP_CENTERS)

    zones = np.zeros(mask.shape, np.int32)
    zones[inside] = labels.flatten() + 1
    return majority_filter(zones, inside, k)

def coherence(patch, region=None):
    Ix, Iy = hlp.get_gradients(patch, region)

    Jxx = np.mean(Ix**2)
    Jyy = np.mean(Iy**2)
    Jxy = np.mean(Ix * Iy)

    top = np.sqrt((Jxx - Jyy)**2 + (4 * (Jxy**2)))
    bottom = Jxx + Jyy
    if bottom == 0:
        return 0

    return top / bottom

def edge_cover(patch, region=None): 
    Ix, Iy = hlp.get_gradients(patch, region)
    mag = np.hypot(Ix, Iy)
    cutoff = np.percentile(mag, 99) / 4
    return np.mean(mag > cutoff)

def classify(patch, region=None):
    Ix, Iy = hlp.get_gradients(patch, region)
    strength = np.mean(np.hypot(Ix, Iy))

    if strength < SMOOTH_CUTOFF:
        return "smooth"
    elif coherence(patch, region) > STREAKS_CUTOFF:
        return "streaks"
    elif edge_cover(patch, region) > SPOTS_CUTOFF:
        return "blotches"
    else:
        return "spots"
    
# ---------- main ----------
img = hlp.load_painting(PAINTING)

scene_mask = make_mask(img, hlp.pick_points(img, SCENE_FILE, redo=False))
ship_mask = make_mask(img, hlp.pick_points(img, SHIP_FILE, redo=False))
env_mask = cv.bitwise_and(scene_mask, cv.bitwise_not(ship_mask))
hlp.show_and_save(env_mask, "Environment mask", "kailua_env_mask.png", cmap="gray")

ship_zones = segment(img, ship_mask, K_SHIP)
env_zones = segment(img, env_mask, K_ENV)

zones = ship_zones.copy()
env = env_zones > 0
zones[env] = env_zones[env] + K_SHIP

hlp.show_and_save(zones, f"Zones (K={K_TOTAL})", f"zones_k{K_TOTAL}.png", cmap="tab10")


# ---------- classify each zone ----------
kernel = np.ones((2 * SHRINK + 1, 2 * SHRINK + 1), np.uint8)
labels = []

for k in range(1, K_TOTAL + 1):
    n, comp = cv.connectedComponents((zones == k).astype(np.uint8))
    piece=0

    for c in range(1, n):                         # each separate region of zone k
        region = cv.erode((comp == c).astype(np.uint8), kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
        if region.sum() < MIN_AREA:
            continue
        piece += 1

        x, y, w, h = cv.boundingRect(region)     
        patch = img[y:y + h, x:x + w]
        reg = region[y:y + h, x:x + w] == 1

        result = classify(patch, reg)
        Ix, Iy = hlp.get_gradients(patch, reg)
        strength = np.mean(np.hypot(Ix, Iy))
        print(f"zone {k}.{piece} | {result} | coh {coherence(patch, reg):.2f} "
              f"| cover {edge_cover(patch, reg):.2f} | strength {strength:.1f}")

        dist = cv.distanceTransform(region, cv.DIST_L2, 5)
        _, _, _, spot = cv.minMaxLoc(dist)
        labels.append((spot, f"{k}.{piece} {result}"))

plt.figure(figsize=(12, 7))
plt.imshow(img)
overlay = np.ma.masked_where(zones == 0, zones)   # outside the mask stays clear
plt.imshow(overlay, cmap="tab10", alpha=0.45, interpolation="nearest", vmin=0, vmax=K_TOTAL)
for (cx, cy), text in labels:
    plt.text(cx, cy, text, color="white", fontsize=8, ha="center", va="center",
             bbox=dict(facecolor="black", alpha=0.5, pad=1.5, edgecolor="none"))
plt.title(f"Zone patterns (K={K_TOTAL})")
plt.axis("off")
plt.savefig("outputs/kailua_zone_patterns.png", dpi=200, bbox_inches="tight")
plt.show()


# ---------- OLD: rectangle test for tuning cutoffs (click 8 patches, label by eye) ----------
'''
tests = hlp.pick_patches(img, 8)
# saved labels from a previous run, use instead of clicking:
# tests = [((1143, 1377, 711, 901), 'blotches'), ((738, 807, 1703, 1854), 'blotches'), ((1268, 1415, 2474, 2752), 'streaks'), ((1522, 1643, 1141, 1455), 'streaks'), ((372, 686, 1117, 1147), 'spots'), ((872, 903, 2386, 2507), 'spots'), ((661, 708, 2371, 2528), 'smooth'), ((111, 247, 1451, 1753), 'smooth')]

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
'''
