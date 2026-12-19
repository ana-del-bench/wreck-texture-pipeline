'''
TEXTURE HELPER FUNCTIONS
'''

import cv2 as cv
import numpy as np
import numpy.linalg as la
import skimage.io as io
import matplotlib.pyplot as plt
import os


def get_gradients(patch, region=None):
    gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)

    Ix = cv.Sobel(gray, cv.CV_64F, 1, 0)
    Iy = cv.Sobel(gray, cv.CV_64F, 0, 1)

    if region is not None:
        return Ix[region], Iy[region]

    return Ix, Iy

def show_and_save(image, title, filename, cmap=None):
    plt.figure()
    plt.imshow(image, cmap=cmap)    #tab10-->zone maps | gray-->grayscale
    plt.title(title)
    plt.savefig("outputs/" + filename, dpi=200, bbox_inches="tight")
    plt.show()

def load_painting(path):
    img = io.imread(path)
    if img.ndim ==2:                #for grayscale
        img = np.dstack([img] * 3)
    return img[:, :, :3]

def pick_patch(img):
    plt.figure()
    plt.imshow(img)
    plt.title("Click two opposite corners to make a patch")
    (x1, y1), (x2, y2) = plt.ginput(2, timeout=0)
    plt.close()

    left, right = sorted([int(x1), int(x2)])
    top, bottom = sorted([int(y1), int(y2)])

    print(f"img[{top}:{bottom}, {left}:{right}]")
    return img[top:bottom, left:right]

def pick_patches(img, n):
    plt.figure()
    plt.imshow(img)
    plt.title("Click two opposite corners for each patch")

    boxes = []
    for i in range(n):
        (x1, y1), (x2, y2) = plt.ginput(2, timeout=0)
        left, right = sorted([int(x1), int(x2)])
        top, bottom = sorted([int(y1), int(y2)])
        boxes.append((top, bottom, left, right))

        box = plt.Rectangle((left, top), right - left, bottom - top,
                            edgecolor="red", facecolor="none", linewidth=2)
        plt.gca().add_patch(box)
        plt.text(left, top - 15, str(i + 1), color="red", fontsize=12)
        plt.draw()

    patches = []
    for i, box in enumerate(boxes):
        mine = input(f"Patch {i + 1}, your answer: ")
        patches.append((box, mine))

    plt.close()
    print(patches)
    return patches

def pick_points(img, path=None, redo=False):
    if path and os.path.exists(path) and not redo:
        print("loaded points from", path)
        return np.load(path)

    plt.figure(figsize=(13, 8))
    plt.imshow(img)
    plt.title("Click around the ship. Right-click to undo. Press Enter to finish.")
    points = plt.ginput(n=-1, timeout=0)
    plt.close()

    points = np.round(points).astype(np.int32)

    if path:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        np.save(path, points)
        print("saved", len(points), "points to", path)

    return points

