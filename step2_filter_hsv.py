import cv2
import numpy as np

def step2_gaussian_and_hsv_filter(hsv_img, B):
    """
    Step 2: Remove noise using Gaussian filter and filter out non-lane colors (yellow/white) in HSV.

    Args:
        hsv_img: Input HSV image from Step 1
        B: Binary image from Step 1 (all ones)

    Returns:
        lane_mask: Binary image where only lane colors (white/yellow) are 1, rest 0
    """
    # Apply Gaussian blur to smooth the image and remove small artifacts
    blurred = cv2.GaussianBlur(hsv_img, (5, 5), 0)

    # Define HSV ranges for white and yellow lanes
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])

    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([35, 255, 255])

    # Create masks for white and yellow
    mask_white = cv2.inRange(blurred, lower_white, upper_white)
    mask_yellow = cv2.inRange(blurred, lower_yellow, upper_yellow)

    # Combine masks
    lane_mask = cv2.bitwise_or(mask_white, mask_yellow)

    # Apply Step 1 binary image B as a mask (optional, keeps shape consistency)
    lane_mask = cv2.bitwise_and(lane_mask, lane_mask, mask=B)

    # Convert to binary 0/1
    lane_mask = (lane_mask > 0).astype(np.uint8)

    return lane_mask
