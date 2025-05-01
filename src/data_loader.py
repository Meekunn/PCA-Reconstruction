import os
import sys
import numpy as np
from skimage import io
import re
import cv2
from PIL import Image

def load_cave_cube(data_path, scene_name=None):
    scene_dirs = []
    for item in os.listdir(data_path):
        item_path = os.path.join(data_path, item)
        if os.path.isdir(item_path) and item.endswith('_ms'):
            nested_dir = os.path.join(item_path, item)
            if os.path.isdir(nested_dir):
                scene_dirs.append((item, nested_dir))

    if not scene_dirs:
        raise ValueError(f"No CAVE scenes found in {data_path}")

    if scene_name:
        scene_dirs = [(name, path) for name, path in scene_dirs if name == scene_name]
        if not scene_dirs:
            raise ValueError(f"Scene '{scene_name}' not found")

    selected_scene, scene_path = scene_dirs[0]
    if scene_name is None:
        print(f"Loading scene: {selected_scene}")

    # Load all band images for this scene
    band_files = []
    for file in os.listdir(scene_path):
        match = re.match(rf'{selected_scene}_(\d+)\.png', file)
        if match:
            band_num = int(match.group(1))
            band_files.append((band_num, os.path.join(scene_path, file)))

    # Sort by band number
    band_files.sort(key=lambda x: x[0])

    if not band_files:
        raise ValueError(f"No band images found for scene {selected_scene}")

    # Load bands and stack them into a cube
    bands = []
    for band_num, file_path in band_files:
        img = io.imread(file_path)
        bands.append(img)

    # Stack bands along a new axis: (num_bands, H, W) -> (H, W, num_bands)
    cube = np.stack(bands, axis=-1)

    print(f"Loaded hyperspectral cube: {cube.shape[0]}x{cube.shape[1]}x{cube.shape[2]} bands from {selected_scene}")
    return cube, selected_scene


# Function to load anime images and reducing size to 64 x 64 pixels
def load_anime_images(data_path,size=64,total=500):
    X = []
    X_flat = []
    count = 1

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Directory '{data_path}' not found. Please check the path.")

    print(f"Loading images from: {data_path}")
    print("Loading...")

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.webp'}

    for img in os.listdir(data_path):
        if count == total + 1:
            break
        
        img_path = os.path.join(data_path, img)
        
        if os.path.isdir(img_path):
            continue
        
        _, ext = os.path.splitext(img)
        if ext.lower() not in image_extensions:
            continue
        
        img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img_array is None:
            print(f"\nWarning: Could not load {img}, skipping...")
            continue
        
        sys.stdout.write("\r" + str(count) + " / " + str(total))
        sys.stdout.flush()
        
        img_pil = Image.fromarray(img_array)
        # Use LANCZOS resampling
        img_64x64 = np.array(img_pil.resize((size, size), Image.LANCZOS))
        X.append(img_64x64)
        img_array = img_64x64.flatten()
        X_flat.append(img_array)
        count += 1

    print()
    print(f"Done! Loaded {len(X)} images.")
    
    if len(X) == 0:
        print("Warning: No images were loaded. Check that the directory contains valid image files.")
    
    return X, X_flat