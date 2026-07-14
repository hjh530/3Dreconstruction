"""Matching pair generation: sequential nearest-neighbor based on VGGT poses."""
import numpy as np


def generate_pairs(image_names, extrinsics, mode='sequential', nn_frames=20):
    """Generate image pairs for matching.

    Args:
        image_names: list of image filenames
        extrinsics: (N, 3, 4) array of camera extrinsics
        mode: 'sequential' — each frame matches its `nn_frames` nearest neighbors
                                 by camera center distance (default for normal data)
              'exhaustive' — all possible pairs N*(N-1)/2 (for small scenes)
        nn_frames: number of nearest neighbor frames per image (default: 20)

    Returns:
        list of (i, j) tuples
    """
    N = len(image_names)

    if mode == 'exhaustive' or N <= nn_frames:
        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        print(f"Pairs: {len(pairs)} (exhaustive, {N} images)")
        return pairs

    # Sequential nearest-neighbor by VGGT camera center distance
    centers = -np.einsum('aij,aj->ai',
                         extrinsics[:, :3, :3].transpose(0, 2, 1),
                         extrinsics[:, :3, 3])

    pairs = set()
    for i in range(N):
        dists = np.linalg.norm(centers - centers[i], axis=1)
        # Sort by distance, skip self (index 0), take top nn_frames
        for j in np.argsort(dists)[1:nn_frames + 1]:
            pairs.add((min(i, j), max(i, j)))

    pairs = sorted(pairs)
    print(f"Pairs: {len(pairs)} (sequential, {N} images, {nn_frames} NN per frame)")
    return pairs
