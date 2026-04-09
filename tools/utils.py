from __future__ import division
import numpy as np
import cv2
import imageio


def save_images(images, size, image_path):
    return imsave(inverse_transform(images), size, image_path)


def save_images2(images, size, image_path):
    return imsave(images, size, image_path)


def imread(path, is_grayscale=False):
    if is_grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return img.astype(float)
    else:
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(float)


def save_source(images, size, path):
    img = merge(images, size)
    mean = np.array([104., 117., 124.])
    img = np.uint8(img + mean)
    cv2.imwrite(path, img[:, :, [2, 1, 0]])


def merge(images, size):
    h, w = images.shape[1], images.shape[2]
    img = np.zeros((h * size[0], w * size[1], 3))
    for idx, image in enumerate(images):
        i = idx % size[1]
        j = idx // size[1]
        img[j * h:j * h + h, i * w:i * w + w, :] = image
    return img


def imsave(images, size, path):
    merged = merge(images, size)
    out = (merged * 255).astype(np.uint8)
    imageio.imwrite(path, out)


def inverse_transform(images):
    return (images + 1.) / 2.
