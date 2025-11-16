# Step 1: Convert RGB to HSV and create binary image B

import cv2
import numpy as np

def step1_rgb_to_hsv_binary(img):
    
    # Convert RGB to HSV
    hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    # Create binary image B, all pixels = 1
    B = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8)
    
    return hsv_img, B
