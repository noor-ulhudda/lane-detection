import numpy as np
from PIL import Image
import os

def hysteresis_thresholding(img, Th, Tl):
    h, w = img.shape
    strong = 255
    weak = 75

    res = np.zeros((h, w), dtype=np.uint8)

    strong_i, strong_j = np.where(img >= Th)
    weak_i, weak_j = np.where((img < Th) & (img >= Tl))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    # Recursive edge tracking
    def follow_edges(i, j):
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w:
                    if res[ni, nj] == weak:
                        res[ni, nj] = strong
                        follow_edges(ni, nj)

    for i in range(1, h-1):
        for j in range(1, w-1):
            if res[i, j] == strong:
                follow_edges(i, j)

    
    res[res != strong] = 0

    return res

def process_hysteresis(out_dir, sigma, Th, Tl, run_id=None):
    for file in os.listdir(out_dir):
        if file.endswith(f"_NMS_{sigma}.jpg"):
            nms_path = os.path.join(out_dir, file)
            NMS = np.array(Image.open(nms_path).convert("L"))

            final = hysteresis_thresholding(NMS, Th, Tl)

            base_name = file.replace(f"_NMS_{sigma}.jpg", "")
            
            
            if run_id is not None:
                save_name = f"{base_name}_final_{sigma}_Th{Th}_Tl{Tl}_{run_id}.jpg"
            else:
                save_name = f"{base_name}_final_{sigma}.jpg"

            final_img = Image.fromarray(final)
            final_img.save(os.path.join(out_dir, save_name))
