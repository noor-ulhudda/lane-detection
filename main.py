# bsai23048
# Noor Ul Hudda
# Assignment-04

import argparse
import os
import numpy as np
from PIL import Image, ImageDraw
import cv2

# Import all the step modules
from step1_hsv import step1_rgb_to_hsv_binary
from step2_filter_hsv import step2_gaussian_and_hsv_filter
from step3_canny import step3_canny_edges
from step4_roi import step4_roi
from step5_hough import HoughLines
from step6_line_filter import LaneFilter
from step7_lr import LinearRegressionLanes

def process_images(input_folder, output_folder):
    """
    Process all images in the input folder through the lane detection pipeline
    """
    # Create step output folders
    step_folders = {
        'step1': '01_hsv_conversion',
        'step2': '02_color_filtering', 
        'step3': '03_canny_edges',
        'step4': '04_roi_masking',
        'step5': '05_hough_lines',
        'step6': '06_final_lanes',
        'step7': '07_linear_regression'
    }
    
    for folder_name in step_folders.values():
        folder_path = os.path.join(output_folder, folder_name)
        os.makedirs(folder_path, exist_ok=True)

    # Loop through input images
    image_files = [f for f in os.listdir(input_folder) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.bmp'))]
    
    if not image_files:
        print(f"No images found in {input_folder}")
        return

    for img_name in image_files:
        img_path = os.path.join(input_folder, img_name)
        print(f"\nProcessing: {img_name}")

        try:
            # Load image
            img = Image.open(img_path).convert("RGB")
            img_rgb = np.array(img)
            height, width = img_rgb.shape[:2]

            # -------------------------------
            # STEP 1 — HSV + Binary Output
            # -------------------------------
            print("  Step 1: HSV conversion...")
            rgb_converted, B = step1_rgb_to_hsv_binary(img_rgb)

            # Save HSV converted image
            Image.fromarray(rgb_converted).save(
                os.path.join(output_folder, step_folders['step1'], f"hsv_{img_name}")
            )
            # Save binary mask
            Image.fromarray((B * 255).astype(np.uint8)).save(
                os.path.join(output_folder, step_folders['step1'], f"binary_{img_name}")
            )

            # -------------------------------
            # STEP 2 — Gaussian + HSV Filter
            # -------------------------------
            print("  Step 2: Color filtering...")
            lane_mask = step2_gaussian_and_hsv_filter(img_rgb, B)
            
            # Create visualization of filtered lanes
            filtered_vis = img_rgb.copy()
            filtered_vis[lane_mask == 0] = filtered_vis[lane_mask == 0] // 2  # Darken non-lane areas
            
            Image.fromarray(filtered_vis).save(
                os.path.join(output_folder, step_folders['step2'], f"filtered_{img_name}")
            )

            # -------------------------------
            # STEP 3 — Canny Edge Detection
            # -------------------------------
            print("  Step 3: Canny edge detection...")
            # Convert to grayscale
            gray = (0.299 * img_rgb[..., 0] +
                    0.587 * img_rgb[..., 1] +
                    0.114 * img_rgb[..., 2]).astype(np.uint8)

            # Apply lane mask to grayscale
            gray_masked = (gray * lane_mask).astype(np.uint8)

            edges = step3_canny_edges(gray_masked, lane_mask)
            Image.fromarray(edges).save(
                os.path.join(output_folder, step_folders['step3'], f"edges_{img_name}")
            )

            # -------------------------------
            # STEP 4 — Region of Interest
            # -------------------------------
            print("  Step 4: ROI masking...")
            roi_edges = step4_roi(edges)
            
            # Create visualization of ROI
            roi_vis = img_rgb.copy()
            roi_mask = np.zeros_like(edges)
            roi_mask[roi_edges > 0] = 255
            roi_vis[roi_mask == 255] = [255, 0, 0]  # Highlight ROI in red
            
            Image.fromarray(roi_edges).save(
                os.path.join(output_folder, step_folders['step4'], f"roi_edges_{img_name}")
            )
            Image.fromarray(roi_vis).save(
                os.path.join(output_folder, step_folders['step4'], f"roi_visualization_{img_name}")
            )

            # -------------------------------
            # STEP 5 — Hough Line Detection
            # -------------------------------
            print("  Step 5: Hough line detection...")
            hough = HoughLines(rho_resolution=1, theta_resolution=1)
            lines_params = hough.detect(roi_edges, threshold=50)
            
            # Convert parameters to Cartesian coordinates
            lines_cartesian = hough.convert_to_cartesian(lines_params, roi_edges.shape)
            
            # Save lines parameters
            with open(os.path.join(output_folder, step_folders['step5'], f"lines_{img_name}.txt"), "w") as f:
                for i, (rho, theta) in enumerate(lines_params):
                    f.write(f"Line {i}: rho={rho:.2f}, theta={theta:.2f} rad\n")
            
            # Visualize Hough lines
            hough_vis = img_rgb.copy()
            for line in lines_cartesian:
                x1, y1, x2, y2 = line
                cv2.line(hough_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            Image.fromarray(hough_vis).save(
                os.path.join(output_folder, step_folders['step5'], f"hough_lines_{img_name}")
            )

            # -------------------------------
            # STEP 6 — Lane Filtering & Linear Regression
            # -------------------------------
            print("  Step 6: Lane filtering and regression...")
            lane_filter = LaneFilter(min_slope=0.3, max_slope=3.0)
            left_lines, right_lines = lane_filter.group(lines_cartesian)
            
            # Fit lanes using linear regression
            left_lane, right_lane = lane_filter.fit_lanes(left_lines, right_lines, img_rgb.shape[:2])
            
            # Create final result visualization
            final_vis = img_rgb.copy()
            
            # Draw all detected lines (transparent)
            for line in left_lines:
                x1, y1, x2, y2 = line
                cv2.line(final_vis, (x1, y1), (x2, y2), (255, 100, 100), 2)
            
            for line in right_lines:
                x1, y1, x2, y2 = line
                cv2.line(final_vis, (x1, y1), (x2, y2), (100, 255, 100), 2)
            
            # Draw fitted lanes (bold)
            if left_lane[0] > 0 and left_lane[2] > 0:  # Valid left lane
                x1, y1, x2, y2 = left_lane
                cv2.line(final_vis, (x1, y1), (x2, y2), (0, 0, 255), 5)
            
            if right_lane[0] > 0 and right_lane[2] > 0:  # Valid right lane
                x1, y1, x2, y2 = right_lane
                cv2.line(final_vis, (x1, y1), (x2, y2), (0, 255, 0), 5)
            
            # Add information text
            cv2.putText(final_vis, f"Left lines: {len(left_lines)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(final_vis, f"Right lines: {len(right_lines)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            Image.fromarray(final_vis).save(
                os.path.join(output_folder, step_folders['step6'], f"final_{img_name}")
            )
            
            print(f"  ✓ Completed: {len(left_lines)} left, {len(right_lines)} right lines detected")
                    # -------------------------------
            # STEP 7 — Linear Regression for Lane Fitting
            # -------------------------------
            print("  Step 7: Linear regression for lane fitting...")
            lr_lanes = LinearRegressionLanes()
            left_lane, right_lane = lr_lanes.fit_lanes(left_lines, right_lines, img_rgb.shape[:2])
            
            # Draw final result with fitted lanes
            final_img = lr_lanes.draw_fitted_lanes(img_rgb, left_lane, right_lane, left_lines, right_lines)
            
            Image.fromarray(final_img).save(
                os.path.join(output_folder, step_folders['step6'], f"final_{img_name}")
            )
        except Exception as e:
            print(f"  ✗ Error processing {img_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
        
    print(f"\nProcessing complete! Results saved to: {output_folder}")


def main():
    """
    Main function to handle command line arguments and execute lane detection
    """
    parser = argparse.ArgumentParser(
        description='Lane Detection System for Self-Driving Cars - Assignment 4',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input_folder', 
        type=str, 
        required=True,
        help='Path to input folder containing road images'
    )
    
    parser.add_argument(
        '--output_folder', 
        type=str, 
        required=True,
        help='Path to output folder where results will be saved'
    )
    
    args = parser.parse_args()
    
    # Validate input folder
    if not os.path.exists(args.input_folder):
        print(f"Error: Input folder '{args.input_folder}' does not exist!")
        return
    
    # Create output folder if it doesn't exist
    os.makedirs(args.output_folder, exist_ok=True)
    
    print("=" * 60)
    print("LANE DETECTION SYSTEM - ASSIGNMENT 4")
    print("=" * 60)
    print(f"Input folder: {args.input_folder}")
    print(f"Output folder: {args.output_folder}")
    print("=" * 60)
    
    # Process all images
    process_images(args.input_folder, args.output_folder)
    
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()