import numpy as np
from PIL import Image
import os

def compute_magnitude(fx, fy, scale):
    
    M = np.sqrt(fx.astype(np.float64)**2 + fy.astype(np.float64)**2)

    # Scale down by the same factor used in masks
    M = M / scale

    # Normalize to [0, 255] for saving
    M_min, M_max = M.min(), M.max()
    if M_max > M_min:  
        M = (M - M_min) / (M_max - M_min) * 255
    else:
        M = np.zeros_like(M)

    return M.astype(np.uint8)

def process_magnitude(out_dir, sigma, scale):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Loop over all fx files
    for file in os.listdir(out_dir):
        if file.endswith(f"_fx_{sigma}.jpg"):
            fx_path = os.path.join(out_dir, file)
            fy_path = fx_path.replace(f"_fx_{sigma}.jpg", f"_fy_{sigma}.jpg")

            if os.path.exists(fy_path):
                fx = np.array(Image.open(fx_path).convert("L"))
                fy = np.array(Image.open(fy_path).convert("L"))

                M = compute_magnitude(fx, fy, scale)

                base_name = file.replace(f"_fx_{sigma}.jpg", "")
                mag_name = f"{base_name}_magnitude_{sigma}.jpg"

                M_img = Image.fromarray(M)
                M_img.save(os.path.join(out_dir, mag_name))
