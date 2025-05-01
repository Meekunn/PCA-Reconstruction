import numpy as np
from sklearn.decomposition import PCA
from src.utils import eigens, projection_matrix

def pca_cave_cube_reconstruct(image, n_components=10):
    if image.ndim == 2:
        image = image[:, :, np.newaxis]

    h, w, c = image.shape

    flat_img = image.reshape(-1, c)

    pca = PCA(n_components=min(n_components, c))
    reduced = pca.fit_transform(flat_img)
    reconstructed = pca.inverse_transform(reduced)

    reconstructed_img = reconstructed.reshape(h, w, c)
    return reconstructed_img


def pca_anime_images_reconstruct(image, n_components=10):
    #calculate the data covariance matrix S
    S = np.cov(image)  
    
    #now find eigenvalues and corresponding eigenvectors for S.
    eig_vals, eig_vecs = eigens(S)
    
    #select eigen vectors
    U = eig_vecs[:, range(n_components)]
    
    #reconstruct the images from the lowerdimensional representation to do this, we first need to find the projection_matrix which projects our input data onto the vector space spanned by the eigenvectors
    P = projection_matrix(U) # projection matrix
    
    return P