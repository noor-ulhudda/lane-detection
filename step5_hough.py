import numpy as np
import math

class HoughLines:
    def __init__(self, rho_resolution=1, theta_resolution=1):
        self.rho_resolution = rho_resolution
        self.theta_resolution = theta_resolution * (math.pi / 180)  # Convert to radians
    
    def detect(self, edges, threshold=100):
        """
        Detect lines using Hough Transform
        Returns lines as (rho, theta) pairs
        """
        height, width = edges.shape
        
        # Calculate maximum rho
        max_rho = int(math.sqrt(height**2 + width**2))
        
        # Create accumulator array
        theta_range = int(math.pi / self.theta_resolution)
        accumulator = np.zeros((2 * max_rho, theta_range))
        
        # Get edge points
        y_coords, x_coords = np.where(edges > 0)
        
        # Vote in accumulator
        for i in range(len(x_coords)):
            x, y = x_coords[i], y_coords[i]
            
            for theta_idx in range(theta_range):
                theta = theta_idx * self.theta_resolution
                rho = x * math.cos(theta) + y * math.sin(theta)
                rho_idx = int(rho / self.rho_resolution) + max_rho
                
                if 0 <= rho_idx < accumulator.shape[0]:
                    accumulator[rho_idx, theta_idx] += 1
        
        # Find local maxima in accumulator
        lines = []
        for rho_idx in range(accumulator.shape[0]):
            for theta_idx in range(accumulator.shape[1]):
                if accumulator[rho_idx, theta_idx] > threshold:
                    # Check if this is a local maximum
                    is_max = True
                    for dr in [-1, 0, 1]:
                        for dt in [-1, 0, 1]:
                            if (0 <= rho_idx + dr < accumulator.shape[0] and 
                                0 <= theta_idx + dt < accumulator.shape[1]):
                                if accumulator[rho_idx + dr, theta_idx + dt] > accumulator[rho_idx, theta_idx]:
                                    is_max = False
                    
                    if is_max:
                        rho = (rho_idx - max_rho) * self.rho_resolution
                        theta = theta_idx * self.theta_resolution
                        lines.append((rho, theta))
        
        return lines
    
    def convert_to_cartesian(self, lines, img_shape):
        """
        Convert (rho, theta) lines to Cartesian coordinates (x1, y1, x2, y2)
        """
        cartesian_lines = []
        height, width = img_shape
        
        for rho, theta in lines:
            a = math.cos(theta)
            b = math.sin(theta)
            x0 = a * rho
            y0 = b * rho
            
            # Calculate line endpoints
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            
            cartesian_lines.append((x1, y1, x2, y2))
        
        return cartesian_lines