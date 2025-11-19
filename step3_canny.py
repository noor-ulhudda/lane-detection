import numpy as np

def apply_gaussian(img, size=5, sigma=1.4):
    """Apply Gaussian smoothing"""
    kernel = np.zeros((size, size))
    center = size // 2
    
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    
    kernel = kernel / np.sum(kernel)
    
    pad = size // 2
    img_padded = np.pad(img, pad, mode='constant')
    smoothed = np.zeros_like(img, dtype=np.float32)
    
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            smoothed[i, j] = np.sum(img_padded[i:i+size, j:j+size] * kernel)
    
    return smoothed

def compute_gradient(img):
    """Compute image gradient using Sobel operators"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    img_padded = np.pad(img, 1, mode='constant')
    grad_x = np.zeros_like(img, dtype=np.float32)
    grad_y = np.zeros_like(img, dtype=np.float32)
    
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = img_padded[i:i+3, j:j+3]
            grad_x[i, j] = np.sum(region * sobel_x)
            grad_y[i, j] = np.sum(region * sobel_y)
    
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    direction = np.arctan2(grad_y, grad_x) * (180 / np.pi)
    direction = (direction + 360) % 360  # Convert to 0-360 range
    
    return magnitude, direction, grad_x, grad_y

def non_max_suppression(magnitude, direction):
    """Apply non-maximum suppression"""
    suppressed = np.zeros_like(magnitude)
    direction = (direction + 22.5) % 180  # Shift to make quadrant detection easier
    
    for i in range(1, magnitude.shape[0]-1):
        for j in range(1, magnitude.shape[1]-1):
            angle = direction[i, j]
            mag = magnitude[i, j]
            
            # Determine neighbors based on gradient direction
            if (0 <= angle < 22.5) or (157.5 <= angle < 180):
                neighbors = [magnitude[i, j-1], magnitude[i, j+1]]
            elif 22.5 <= angle < 67.5:
                neighbors = [magnitude[i-1, j-1], magnitude[i+1, j+1]]
            elif 67.5 <= angle < 112.5:
                neighbors = [magnitude[i-1, j], magnitude[i+1, j]]
            else:  # 112.5 <= angle < 157.5
                neighbors = [magnitude[i-1, j+1], magnitude[i+1, j-1]]
            
            if mag >= max(neighbors):
                suppressed[i, j] = mag
    
    return suppressed

def double_threshold(edges, low_ratio=0.1, high_ratio=0.3):
    """Apply double threshold and edge tracking"""
    high_threshold = np.max(edges) * high_ratio
    low_threshold = high_threshold * low_ratio
    
    strong_edges = (edges >= high_threshold)
    weak_edges = ((edges >= low_threshold) & (edges < high_threshold))
    
    # Edge tracking by hysteresis
    final_edges = np.zeros_like(edges, dtype=np.uint8)
    final_edges[strong_edges] = 255
    
    # Connect weak edges to strong edges
    for i in range(1, edges.shape[0]-1):
        for j in range(1, edges.shape[1]-1):
            if weak_edges[i, j]:
                if np.any(strong_edges[i-1:i+2, j-1:j+2]):
                    final_edges[i, j] = 255
    
    return final_edges

def step3_canny_edges(gray_img, lane_mask):
    """
    Step 3: Apply Canny edge detection
    """
    # Step 1: Gaussian smoothing
    smoothed = apply_gaussian(gray_img.astype(np.float32))
    
    # Step 2: Compute gradient
    magnitude, direction, grad_x, grad_y = compute_gradient(smoothed)
    
    # Step 3: Non-maximum suppression
    suppressed = non_max_suppression(magnitude, direction)
    
    # Step 4: Double threshold
    edges = double_threshold(suppressed)
    
    # Apply lane mask to remove edges outside lane areas
    edges = edges * lane_mask
    
    return edges