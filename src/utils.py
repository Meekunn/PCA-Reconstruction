import matplotlib.pyplot as plt
import numpy as np
import os

def save_image(image, path):
    from skimage.io import imsave
    imsave(path, image.astype('uint8'))

def show_image(image, title="Image", band_idx=None):
   
    if len(image.shape) == 2:
        plt.imshow(image, cmap='gray')
    elif len(image.shape) == 3:
        h, w, c = image.shape
        if c == 3:
            plt.imshow(image)
        else:
            # Hyperspectral cube - show specific band or false-color RGB
            if band_idx is not None:
                # Show specific band
                plt.imshow(image[:, :, band_idx], cmap='gray')
                plt.title(f"{title} (Band {band_idx})")
            else:
                # Create false-color RGB visualization
                # Use bands from different spectral regions
                r_idx = 3 * c // 4  # Red channel from higher bands
                g_idx = c // 2      # Green channel from middle bands
                b_idx = c // 4      # Blue channel from lower bands
                
                r = image[:, :, r_idx].astype(float)
                g = image[:, :, g_idx].astype(float)
                b = image[:, :, b_idx].astype(float)
                
                r = (r - r.min()) / (r.max() - r.min() + 1e-10)
                g = (g - g.min()) / (g.max() - g.min() + 1e-10)
                b = (b - b.min()) / (b.max() - b.min() + 1e-10)
                
                false_color = np.stack([r, g, b], axis=-1)
                plt.imshow(false_color)
                plt.title(f"{title} (False-color RGB: bands {b_idx}, {g_idx}, {r_idx})")
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    
    if band_idx is None or len(image.shape) != 3 or image.shape[2] == 3:
        plt.title(title)
    plt.axis("off")
    plt.show()

def standardize(X):  
    mu = np.mean(X, axis = 0) 
    X = X - mu  
    std = np.std(X, axis = 0)  
    std_filled = std.copy()
    std_filled[std == 0] = 1.0
    
    #calculate standardized X called Xbar
    Xbar = (X-mu) / std_filled  
    
    return Xbar, mu, std

def eigens(S):
    #calculate the eigen values and eigen vectors
    eig_val, eig_vec = np.linalg.eigh(S)  
    
    #sorting them in descending order
    sorted_eig  = np.argsort(-eig_val)
    eig_val = eig_val[sorted_eig]
    eig_vec = eig_vec[:, sorted_eig]
    
    return (eig_val, eig_vec)

def projection_matrix(B):
    P = B @ B.T 

    return P