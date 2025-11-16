# Roll Number: XXXXXXX
# Name: Your Name
# Assignment Number: 4

import argparse
import os
import cv2
import numpy as np
from step1_hsv import step1_rgb_to_hsv_binary
from step2_filter_hsv import step2_gaussian_and_hsv_filter

def process_images(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    for img_name in os.listdir(input_folder):
        img_path = os.path.join(input_folder, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image {img_name}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Step 1: RGB → HSV + Binary B
        hsv_img, B = step1_rgb_to_hsv_binary(img)

        # Step 2: Gaussian blur + HSV filtering
        lane_mask = step2_gaussian_and_hsv_filter(hsv_img, B)

        # Save Step 2 output
        output_mask = os.path.join(output_folder, f"step2_{img_name}")
        cv2.imwrite(output_mask, lane_mask * 255)  # scale to 255 for viewing

        print(f"Processed Step 2: {img_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane Detection Steps 1-2")
    parser.add_argument("--input_folder", type=str, required=True, help="Path to input images folder")
    parser.add_argument("--output_folder", type=str, required=True, help="Path to save output images")
    args = parser.parse_args()

    process_images(args.input_folder, args.output_folder)
