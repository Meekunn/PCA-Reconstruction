# PCA Image Reconstruction

A Python implementation of Principal Component Analysis (PCA) for image reconstruction, supporting both grayscale anime images and hyperspectral CAVE dataset images.

## Overview

This project implements PCA-based image reconstruction to compress and reconstruct images using a reduced number of principal components. The implementation includes:

- **Anime Image Reconstruction**: Reconstructs grayscale anime images (64x64) using PCA
- **CAVE Hyperspectral Reconstruction**: Supports reconstruction of hyperspectral image cubes from the CAVE dataset
- **MSE Analysis**: Evaluates reconstruction quality by analyzing Mean Squared Error (MSE) vs. number of principal components
- **Visualization**: Generates comprehensive visualizations of original images, reconstructions, and error analysis

## Features

- Custom PCA implementation using eigenvalue decomposition
- Support for multiple image datasets (anime images, CAVE hyperspectral)
- Automatic image preprocessing and standardization
- Comprehensive error analysis (MSE vs. components)
- Interactive visualizations using Plotly
- Batch processing capabilities

## Installation

### Setup

1. Clone the repository:

```bash
git clone https://github.com/Meekunn/PCA-Reconstruction.git
cd PCA-Reconstruction
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```
PCA-Reconstruction/
├── data/                    # Dataset directory (not tracked in git)
│   ├── ANIME/              # Anime image dataset
│   └── CAVE/               # CAVE hyperspectral dataset
├── notebooks/              # Jupyter notebooks for analysis
├── results/                # Generated visualization results
├── src/                    # Source code
│   ├── data_loader.py     # Image loading utilities
│   ├── reconstruction.py  # PCA reconstruction algorithms
│   └── utils.py           # Helper functions
├── requirements.txt        # Python dependencies
```

## Usage

### Anime Image Reconstruction

The main analysis is performed in the Jupyter notebook:

```python
from src.data_loader import load_anime_images
from src.reconstruction import pca_anime_images_reconstruct
from src.utils import standardize

# Load images
DATA_PATH = 'data/ANIME/'
X, X_flat = load_anime_images(DATA_PATH)

# Perform PCA reconstruction
projection = pca_anime_images_reconstruct(Xbar_train.T, num_components)
reconstructed = Xbar_test @ projection
```

### CAVE Hyperspectral Reconstruction

```python
from src.data_loader import load_cave_cube
from src.reconstruction import pca_cave_cube_reconstruct

# Load hyperspectral cube
cube, scene_name = load_cave_cube('data/CAVE/', scene_name='flowers_ms')

# Reconstruct with specified number of components
reconstructed = pca_cave_cube_reconstruct(cube, n_components=15)
```

## Key Functions

### Data Loading

- `load_anime_images(data_path, size=64, total=500)`: Loads and preprocesses anime images
- `load_cave_cube(data_path, scene_name=None)`: Loads CAVE hyperspectral image cubes

### Reconstruction

- `pca_anime_images_reconstruct(image, n_components=10)`: Performs PCA reconstruction for anime images
- `pca_cave_cube_reconstruct(image, n_components=10)`: Performs PCA reconstruction for hyperspectral cubes

### Utilities

- `standardize(X)`: Standardizes input data (zero mean, unit variance)
- `eigens(S)`: Computes eigenvalues and eigenvectors
- `projection_matrix(B)`: Computes projection matrix from basis vectors

## Results

The project generates several visualization outputs:

- Example results are stored in the `results/` directory.

## Methodology

1. **Data Preprocessing**: Images are loaded, resized (if needed), and standardized
2. **Covariance Matrix**: Compute the covariance matrix of the training data
3. **Eigenvalue Decomposition**: Extract principal components via eigendecomposition
4. **Projection**: Project data onto the subspace spanned by top-k eigenvectors
5. **Reconstruction**: Reconstruct images from the reduced representation
6. **Evaluation**: Compute MSE to assess reconstruction quality
