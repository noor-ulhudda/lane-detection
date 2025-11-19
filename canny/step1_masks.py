import numpy as np
import math
#bsai23048
#noorulhuda
#assignment2
def calculate_filter_size(sigma, T):
    s_half = round(math.sqrt(-math.log(T) * 2 * sigma**2))
    N = 2 * s_half + 1
    return N, s_half

def calculate_gradient(sigma, T):
    N, s_half = calculate_filter_size(sigma, T)
    Y, X = np.meshgrid(np.arange(-s_half, s_half+1), np.arange(-s_half, s_half+1))

    G = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    Gx = -X / (sigma**2) * G
    Gy = -Y / (sigma**2) * G

    scale = 255
    Gx = np.round(Gx * scale).astype(np.int32)
    Gy = np.round(Gy * scale).astype(np.int32)
    print("Gx",Gx)
    print("Gy",Gy)
    print("scale",scale)
    return Gx, Gy, scale
