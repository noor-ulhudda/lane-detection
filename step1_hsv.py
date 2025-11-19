import numpy as np

def rgb_to_hsv(rgb_img):
    """
    Convert RGB image to HSV color space
    """
    r, g, b = rgb_img[:,:,0]/255.0, rgb_img[:,:,1]/255.0, rgb_img[:,:,2]/255.0
    
    max_val = np.max(rgb_img/255.0, axis=2)
    min_val = np.min(rgb_img/255.0, axis=2)
    diff = max_val - min_val
    
    # Hue calculation
    h = np.zeros_like(max_val)
    
    # Red is max
    mask = (max_val == r) & (diff != 0)
    h[mask] = (60 * ((g[mask] - b[mask]) / diff[mask]) + 360) % 360
    
    # Green is max
    mask = (max_val == g) & (diff != 0)
    h[mask] = (60 * ((b[mask] - r[mask]) / diff[mask]) + 120) % 360
    
    # Blue is max
    mask = (max_val == b) & (diff != 0)
    h[mask] = (60 * ((r[mask] - g[mask]) / diff[mask]) + 240) % 360
    
    # Saturation calculation
    s = np.zeros_like(max_val)
    mask = max_val != 0
    s[mask] = diff[mask] / max_val[mask]
    
    # Value calculation
    v = max_val
    
    # Convert to standard ranges: H[0,179], S[0,255], V[0,255]
    h = (h / 2).astype(np.uint8)
    s = (s * 255).astype(np.uint8)
    v = (v * 255).astype(np.uint8)
    
    hsv_img = np.stack([h, s, v], axis=2)
    return hsv_img

def step1_rgb_to_hsv_binary(rgb_img):
    """
    Step 1: Convert RGB to HSV and create binary image
    """
    # Convert to HSV
    hsv_img = rgb_to_hsv(rgb_img)
    
    # Create binary image B (all ones initially)
    B = np.ones((rgb_img.shape[0], rgb_img.shape[1]), dtype=np.uint8)
    
    # Convert back to RGB for display (using OpenCV-like conversion)
    # For visualization purposes
    h, s, v = hsv_img[:,:,0], hsv_img[:,:,1], hsv_img[:,:,2]
    
    # Convert HSV back to RGB for display
    h = h.astype(np.float32) * 2
    s = s.astype(np.float32) / 255.0
    v = v.astype(np.float32) / 255.0
    
    c = v * s
    x = c * (1 - np.abs((h / 60) % 2 - 1))
    m = v - c
    
    r_prime, g_prime, b_prime = np.zeros_like(h), np.zeros_like(h), np.zeros_like(h)
    
    mask = (0 <= h) & (h < 60)
    r_prime[mask], g_prime[mask], b_prime[mask] = c[mask], x[mask], 0
    
    mask = (60 <= h) & (h < 120)
    r_prime[mask], g_prime[mask], b_prime[mask] = x[mask], c[mask], 0
    
    mask = (120 <= h) & (h < 180)
    r_prime[mask], g_prime[mask], b_prime[mask] = 0, c[mask], x[mask]
    
    mask = (180 <= h) & (h < 240)
    r_prime[mask], g_prime[mask], b_prime[mask] = 0, x[mask], c[mask]
    
    mask = (240 <= h) & (h < 300)
    r_prime[mask], g_prime[mask], b_prime[mask] = x[mask], 0, c[mask]
    
    mask = (300 <= h) & (h < 360)
    r_prime[mask], g_prime[mask], b_prime[mask] = c[mask], 0, x[mask]
    
    r = ((r_prime + m) * 255).astype(np.uint8)
    g = ((g_prime + m) * 255).astype(np.uint8)
    b = ((b_prime + m) * 255).astype(np.uint8)
    
    rgb_converted = np.stack([r, g, b], axis=2)
    
    return rgb_converted, B