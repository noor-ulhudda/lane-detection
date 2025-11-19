import numpy as np

def gaussian_blur(img, kernel_size=5, sigma=1.0):
    """
    Apply Gaussian blur to image
    """
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    
    # Create Gaussian kernel
    for i in range(kernel_size):
        for j in range(kernel_size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    
    kernel = kernel / np.sum(kernel)
    
    # Apply convolution
    pad = kernel_size // 2
    img_padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='constant')
    blurred = np.zeros_like(img)
    
    for c in range(3):
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                blurred[i, j, c] = np.sum(
                    img_padded[i:i+kernel_size, j:j+kernel_size, c] * kernel
                )
    
    return blurred.astype(np.uint8)

def rgb_to_hsv_for_filter(rgb_img):
    """
    Simplified HSV conversion for color filtering
    """
    r, g, b = rgb_img[:,:,0]/255.0, rgb_img[:,:,1]/255.0, rgb_img[:,:,2]/255.0
    
    max_val = np.max(rgb_img/255.0, axis=2)
    min_val = np.min(rgb_img/255.0, axis=2)
    diff = max_val - min_val
    
    # Hue calculation
    h = np.zeros_like(max_val)
    
    mask = (max_val == r) & (diff != 0)
    h[mask] = (60 * ((g[mask] - b[mask]) / diff[mask]) + 360) % 360
    
    mask = (max_val == g) & (diff != 0)
    h[mask] = (60 * ((b[mask] - r[mask]) / diff[mask]) + 120) % 360
    
    mask = (max_val == b) & (diff != 0)
    h[mask] = (60 * ((r[mask] - g[mask]) / diff[mask]) + 240) % 360
    
    # Saturation
    s = np.zeros_like(max_val)
    mask = max_val != 0
    s[mask] = diff[mask] / max_val[mask]
    
    # Value
    v = max_val
    
    return h, s, v

def step2_gaussian_and_hsv_filter(rgb_img, B):
    """
    Step 2: Apply Gaussian filter and HSV color filtering
    """
    # Apply Gaussian blur
    blurred = gaussian_blur(rgb_img, kernel_size=5, sigma=1.0)
    
    # Convert to HSV
    h, s, v = rgb_to_hsv_for_filter(blurred)
    
    # Define color ranges for white and yellow lanes
    # White: low saturation, high value
    white_mask = (s < 0.2) & (v > 0.7)
    
    # Yellow: hue around 30-60, medium-high saturation
    yellow_mask = ((h >= 30) & (h <= 60)) & (s > 0.4) & (v > 0.5)
    
    # Combine masks
    lane_mask = (white_mask | yellow_mask).astype(np.uint8)
    
    # Update binary image B
    B_filtered = B * lane_mask
    
    return B_filtered