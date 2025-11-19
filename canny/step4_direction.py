import numpy as np
from PIL import Image
import os

def compute_direction(fx, fy):
    # Compute gradient direction in radians
    theta = np.arctan2(fy.astype(np.float64), fx.astype(np.float64))

    
    theta_deg = np.degrees(theta) % 180  

    
    quantized = np.zeros_like(theta_deg)

    quantized[(theta_deg >= 0)   & (theta_deg < 22.5)]  = 0
    quantized[(theta_deg >= 157.5) & (theta_deg < 180)] = 0
    quantized[(theta_deg >= 22.5) & (theta_deg < 67.5)] = 45
    quantized[(theta_deg >= 67.5) & (theta_deg < 112.5)] = 90
    quantized[(theta_deg >= 112.5) & (theta_deg < 157.5)] = 135

    # Normalize to [0, 255] for saving
    quantized_img = (quantized / 180.0) * 255
    return quantized_img.astype(np.uint8)

def process_direction(out_dir, sigma):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    for file in os.listdir(out_dir):
        if file.endswith(f"_fx_{sigma}.jpg"):
            fx_path = os.path.join(out_dir, file)
            fy_path = os.path.join(out_dir, file.replace(f"_fx_{sigma}.jpg", f"_fy_{sigma}.jpg"))

            if os.path.exists(fy_path):
                fx = np.array(Image.open(fx_path).convert("L"))
                fy = np.array(Image.open(fy_path).convert("L"))

                theta = compute_direction(fx, fy)

                base_name = file.replace(f"_fx_{sigma}.jpg", "")
                theta_img = Image.fromarray(theta)
                theta_img.save(os.path.join(out_dir, f"{base_name}_quantized_{sigma}.jpg"))
