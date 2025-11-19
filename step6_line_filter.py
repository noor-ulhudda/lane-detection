import numpy as np
import math

class LaneFilter:
    def __init__(self, min_slope=0.3, max_slope=5.0):
        self.min_slope = min_slope
        self.max_slope = max_slope
    
    def calculate_slope(self, line):
        """Calculate slope of a line given as (x1, y1, x2, y2)"""
        x1, y1, x2, y2 = line
        
        if x2 - x1 == 0:  # Vertical line
            return float('inf')
        
        return (y2 - y1) / (x2 - x1)
    
    def group(self, lines):
        """
        Group lines into left and right lanes based on slope
        Returns: (left_lines, right_lines)
        """
        left_lines = []
        right_lines = []
        
        for line in lines:
            slope = self.calculate_slope(line)
            
            # Filter out horizontal lines and extreme slopes
            if abs(slope) < self.min_slope or abs(slope) > self.max_slope:
                continue
            
            # Left lane: negative slope (as x increases, y decreases)
            if slope < 0:
                left_lines.append(line)
            # Right lane: positive slope (as x increases, y increases)
            else:
                right_lines.append(line)
        
        return left_lines, right_lines
    
    def fit_lanes(self, left_lines, right_lines, img_shape):
        """
        Fit linear regression to left and right lane points
        Returns: (left_lane, right_lane) as (x1, y1, x2, y2)
        """
        height, width = img_shape
        
        # Extract points from lines
        left_points = []
        right_points = []
        
        for line in left_lines:
            x1, y1, x2, y2 = line
            left_points.extend([(x1, y1), (x2, y2)])
        
        for line in right_lines:
            x1, y1, x2, y2 = line
            right_points.extend([(x1, y1), (x2, y2)])
        
        # Calculate line endpoints for drawing
        y_bottom = height
        y_top = int(height * 0.6)
        
        if left_points:
            # Simple averaging for left lane
            left_x = [p[0] for p in left_points]
            left_y = [p[1] for p in left_points]
            
            # Linear regression: y = mx + b
            n = len(left_x)
            if n > 0:
                sum_x = sum(left_x)
                sum_y = sum(left_y)
                sum_xy = sum(x*y for x,y in zip(left_x, left_y))
                sum_x2 = sum(x*x for x in left_x)
                
                denominator = n * sum_x2 - sum_x * sum_x
                if denominator != 0:
                    left_slope = (n * sum_xy - sum_x * sum_y) / denominator
                    left_intercept = (sum_y - left_slope * sum_x) / n
                else:
                    left_slope = 0.5
                    left_intercept = height // 2
                
                x_left_bottom = int((y_bottom - left_intercept) / left_slope)
                x_left_top = int((y_top - left_intercept) / left_slope)
            else:
                x_left_bottom = width * 0.1
                x_left_top = width * 0.4
        else:
            x_left_bottom = width * 0.1
            x_left_top = width * 0.4
        
        if right_points:
            # Simple averaging for right lane
            right_x = [p[0] for p in right_points]
            right_y = [p[1] for p in right_points]
            
            # Linear regression: y = mx + b
            n = len(right_x)
            if n > 0:
                sum_x = sum(right_x)
                sum_y = sum(right_y)
                sum_xy = sum(x*y for x,y in zip(right_x, right_y))
                sum_x2 = sum(x*x for x in right_x)
                
                denominator = n * sum_x2 - sum_x * sum_x
                if denominator != 0:
                    right_slope = (n * sum_xy - sum_x * sum_y) / denominator
                    right_intercept = (sum_y - right_slope * sum_x) / n
                else:
                    right_slope = 0.5
                    right_intercept = height // 2
                
                x_right_bottom = int((y_bottom - right_intercept) / right_slope)
                x_right_top = int((y_top - right_intercept) / right_slope)
            else:
                x_right_bottom = width * 0.9
                x_right_top = width * 0.6
        else:
            x_right_bottom = width * 0.9
            x_right_top = width * 0.6
        
        left_lane = (int(x_left_bottom), int(y_bottom), int(x_left_top), int(y_top))
        right_lane = (int(x_right_bottom), int(y_bottom), int(x_right_top), int(y_top))
        
        return left_lane, right_lane