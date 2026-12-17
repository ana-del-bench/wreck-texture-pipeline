'''
TEXTURE HELPER FUNCTIONS
'''

import cv2 as cv
import numpy as np
import numpy.linalg as la
import skimage.io as io
import matplotlib.pyplot as plt


def get_gradients(patch):
    gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)

    Ix = cv.Sobel(gray, cv.CV_64F, 1, 0)
    Iy = cv.Sobel(gray, cv.CV_64F, 0, 1)

    return Ix, Iy

def show_and_save(image, title, filename, cmap=None):
    plt.figure()
    plt.imshow(image, cmap=cmap)    #tab10-->zone maps | gray-->grayscale
    plt.title(title)
    plt.savefig("outputs/" + filename, dpi=200, bbox_inches="tight")
    plt.show()

def load_painting(path):
    img = io.imread(path)
    return img[:, :, :3]