"""Synthetic ANTs transformations and images shared by the tests that run ANTs."""

import os

import nibabel as nib
import numpy as np
from scipy.io import savemat

# An affine in ITK (LPS) convention: an anisotropic scaling and a translation, and a
# constant displacement as the warp. The scaling makes the order of the chain matter.
ITK_MATRIX = np.diag([1.5, 0.8, 1.25])
ITK_TRANSLATION = np.array([3.0, -2.0, 4.0])
WARP_LPS = np.array([5.0, 3.0, -6.0])

# The grid of the warps and of the images: 64 voxels of 2.5 mm centred on the origin
SHAPE = (64, 64, 64)
GRID = np.diag([2.5, 2.5, 2.5, 1.0])
GRID[:3, 3] = -80.0


def save_ants_transforms(xfm_dir, with_warp=True, linear="affine"):
    """Write an ANTs affine (and a warp with its inverse) with the clabtoolkit names.

    The affine is saved with the desc entity given by linear ("affine" or "rigid").
    Returns the common name of the transformations.
    """
    xfm = os.path.join(xfm_dir, "sub-01_from-T1w_to-dwi")
    savemat(
        xfm + f"_desc-{linear}_xfm.mat",
        {
            "AffineTransform_double_3_3": np.r_[
                ITK_MATRIX.ravel(), ITK_TRANSLATION
            ].reshape(-1, 1),
            "fixed": np.zeros((3, 1)),
        },
        format="4",
    )
    if with_warp:
        for desc, disp in (("warp", WARP_LPS), ("iwarp", -WARP_LPS)):
            field = np.broadcast_to(disp, SHAPE + (1, 3)).astype(np.float32)
            img = nib.Nifti1Image(field, GRID)
            img.header.set_intent("vector")
            nib.save(img, xfm + f"_desc-{desc}_xfm.nii.gz")
    return xfm


def grid_coordinates():
    """RAS coordinates (mm) of every voxel of the grid, with shape (n_voxels, 3)."""
    ijk = np.indices(SHAPE).reshape(3, -1).T
    return nib.affines.apply_affine(GRID, ijk)


def save_blob(filename, center, sigma=3.0):
    """Save a Gaussian blob centred on a RAS point (mm)."""
    xyz = grid_coordinates()
    blob = np.exp(-np.sum((xyz - center) ** 2, axis=1) / (2 * sigma**2))
    nib.save(nib.Nifti1Image(blob.reshape(SHAPE).astype(np.float32), GRID), filename)


def image_centroid(filename):
    """Intensity weighted centroid (RAS mm) of an image on the grid."""
    values = nib.load(filename).get_fdata().reshape(-1)
    return values @ grid_coordinates() / values.sum()
