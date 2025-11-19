import numpy as np
import cv2

class LinearRegressionLanes:
    def __init__(self):
        self.left_slope = 0
        self.left_intercept = 0
        self.right_slope = 0
        self.right_intercept = 0
    
    def fit_lanes(self, left_lines, right_lines, img_shape):
        """
        Fit linear regression to left and right lane points
        Returns fitted lane coordinates for drawing
        """
        height, width = img_shape
        
        # Extract all points from left lane lines
        left_points = []
        for line in left_lines:
            x1, y1, x2, y2 = line
            left_points.append((x1, y1))
            left_points.append((x2, y2))
        
        # Extract all points from right lane lines  
        right_points = []
        for line in right_lines:
            x1, y1, x2, y2 = line
            right_points.append((x1, y1))
            right_points.append((x2, y2))
        
        # Fit left lane using linear regression
        if left_points:
            left_x = [p[0] for p in left_points]
            left_y = [p[1] for p in left_points]
            self.left_slope, self.left_intercept = self.linear_regression(left_x, left_y)
        else:
            self.left_slope, self.left_intercept = -0.5, height * 0.8  # Default values
        
        # Fit right lane using linear regression
        if right_points:
            right_x = [p[0] for p in right_points]
            right_y = [p[1] for p in right_points]
            self.right_slope, self.right_intercept = self.linear_regression(right_x, right_y)
        else:
            self.right_slope, self.right_intercept = 0.5, height * 0.6  # Default values
        
        # Calculate line endpoints for drawing (within ROI)
        y_bottom = height
        y_top = int(height * 0.6)
        
        # Left lane endpoints
        if abs(self.left_slope) > 0.001:  # Avoid division by zero
            x_left_bottom = int((y_bottom - self.left_intercept) / self.left_slope)
            x_left_top = int((y_top - self.left_intercept) / self.left_slope)
        else:
            x_left_bottom = int(width * 0.1)
            x_left_top = int(width * 0.4)
        
        # Right lane endpoints
        if abs(self.right_slope) > 0.001:  # Avoid division by zero
            x_right_bottom = int((y_bottom - self.right_intercept) / self.right_slope)
            x_right_top = int((y_top - self.right_intercept) / self.right_slope)
        else:
            x_right_bottom = int(width * 0.9)
            x_right_top = int(width * 0.6)
        
        left_lane = (x_left_bottom, y_bottom, x_left_top, y_top)
        right_lane = (x_right_bottom, y_bottom, x_right_top, y_top)
        
        return left_lane, right_lane
    
    def linear_regression(self, x_points, y_points):
        """
        Perform linear regression using least squares method
        Returns: slope, intercept
        """
        if len(x_points) < 2:
            return 0, 0
            
        x = np.array(x_points)
        y = np.array(y_points)
        
        n = len(x)
        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xy = np.sum(x * y)
        sum_x2 = np.sum(x * x)
        
        # Calculate slope (m) and intercept (b) for y = mx + b
        denominator = n * sum_x2 - sum_x * sum_x
        if abs(denominator) < 1e-10:  # Avoid division by zero
            return 0, np.mean(y) if len(y) > 0 else 0
        
        slope = (n * sum_xy - sum_x * sum_y) / denominator
        intercept = (sum_y - slope * sum_x) / n
        
        return slope, intercept
    
    def draw_fitted_lanes(self, image, left_lane, right_lane, left_lines, right_lines):
        """
        Draw the fitted lanes on the image
        """
        result_img = image.copy()
        
        # Draw individual detected lines (thin, semi-transparent)
        for line in left_lines:
            x1, y1, x2, y2 = line
            cv2.line(result_img, (x1, y1), (x2, y2), (255, 100, 100), 2)
        
        for line in right_lines:
            x1, y1, x2, y2 = line
            cv2.line(result_img, (x1, y1), (x2, y2), (100, 255, 100), 2)
        
        # Draw fitted lanes (thick, solid)
        x1, y1, x2, y2 = left_lane
        cv2.line(result_img, (x1, y1), (x2, y2), (0, 0, 255), 5)  # Red for left lane
        
        x1, y1, x2, y2 = right_lane
        cv2.line(result_img, (x1, y1), (x2, y2), (0, 255, 0), 5)  # Green for right lane
        
        # Add lane information
        cv2.putText(result_img, f"Left lines: {len(left_lines)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result_img, f"Right lines: {len(right_lines)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return result_img