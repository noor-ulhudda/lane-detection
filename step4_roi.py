import numpy as np

def step4_roi(edges):
    """
    Step 4: Apply Region of Interest (ROI) mask
    """
    height, width = edges.shape
    
    # Define trapezoid region covering lower half of image
    # Adjust these points based on your camera position
    bottom_left = (width * 0.1, height)
    bottom_right = (width * 0.9, height)
    top_left = (width * 0.4, height * 0.6)
    top_right = (width * 0.6, height * 0.6)
    
    # Create mask
    mask = np.zeros_like(edges)
    
    # Define polygon vertices
    vertices = np.array([
        [bottom_left, top_left, top_right, bottom_right]
    ], dtype=np.int32)
    
    # Fill polygon with white
    from PIL import Image, ImageDraw
    
    mask_pil = Image.fromarray(mask)
    draw = ImageDraw.Draw(mask_pil)
    draw.polygon([
        (bottom_left[0], bottom_left[1]),
        (top_left[0], top_left[1]),
        (top_right[0], top_right[1]),
        (bottom_right[0], bottom_right[1])
    ], fill=255)
    
    mask = np.array(mask_pil)
    
    # Apply mask to edges
    roi_edges = edges & (mask > 0)
    
    return roi_edges