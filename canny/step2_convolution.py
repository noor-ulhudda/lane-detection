import numpy as np
from PIL import Image
import os

def convolve2d(image, kernel):
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    h, w = image.shape
    output = np.zeros((h, w))

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

def apply_masks(img_array, Gx, Gy):
    fx = convolve2d(img_array, Gx)
    fy = convolve2d(img_array, Gy)
    return fx, fy

def process_images(img_dir, out_dir, Gx, Gy, sigma):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    for file in os.listdir(img_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg", ".tif")):
            img_path = os.path.join(img_dir, file)
            img = Image.open(img_path).convert("L")   # grayscale
            img_array = np.array(img)

            fx, fy = apply_masks(img_array, Gx, Gy)

            fx_img = Image.fromarray(np.uint8(np.clip(fx, 0, 255)))
            fy_img = Image.fromarray(np.uint8(np.clip(fy, 0, 255)))

            base_name = os.path.splitext(file)[0]
            fx_img.save(os.path.join(out_dir, f"{base_name}_fx_{sigma}.jpg"))
            fy_img.save(os.path.join(out_dir, f"{base_name}_fy_{sigma}.jpg"))

