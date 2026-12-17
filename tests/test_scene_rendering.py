"""Scenes rendered off screen with BrainPlotter.plot_scene: image slices and cut surfaces."""

import warnings

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pv.OFF_SCREEN = True

from matplotlib.image import imread  # noqa: E402

from clabtoolkit.visualizationtools import BrainPlotter  # noqa: E402
from clabtoolkit.volumetools import Volume  # noqa: E402


@pytest.fixture
def volume():
    """Distance to the center (mm) on a 2 mm grid, a red outline and a mask sphere."""
    x, y, z = np.mgrid[:40, :40, :40]
    data = 2.0 * np.sqrt((x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -40
    vol = Volume(data, affine)
    vol.add_outline(
        pv.Sphere(radius=20, theta_resolution=60, phi_resolution=60),
        name="s",
        color="red",
        width=3,
    )
    vol.set_mask(pv.Sphere(radius=30, theta_resolution=60, phi_resolution=60))
    return vol


def _render(scene, path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        BrainPlotter().plot_scene(
            scene, save_path=str(path), window_size=(500, 500), colorbar=False, **kwargs
        )
    return np.round(imread(path) * 255).astype(np.uint8)  # PNG read as 0-1 floats


def test_slice_with_its_outline_is_rendered(volume, tmp_path):
    (face,) = volume.cutaway((0, 0, 0), "S")
    img = _render([face], tmp_path / "slice.png", views="dorsal")
    rgb = img[..., :3].astype(int)
    red = (rgb[..., 0] > 200) & (rgb[..., 1] < 60) & (rgb[..., 2] < 60)
    gray = (
        (np.abs(rgb[..., 0] - rgb[..., 1]) < 3)
        & (np.abs(rgb[..., 1] - rgb[..., 2]) < 3)
        & (rgb[..., 0] > 20)
        & (rgb[..., 0] < 235)
    )
    assert red.sum() > 100  # the rim of the sphere
    assert gray.sum() > 5000  # the image, inside the mask


def test_cutaway_scene_is_rendered(volume, tmp_path):
    at, remove = (0, 0, 0), "LAS"
    scene = volume.cutaway(at, remove) + [
        volume.get_outline_surface("s").clip(at, remove)
    ]
    img = _render(scene, tmp_path / "cutaway.png", views="lateral")
    assert img[..., :3].std() > 10  # not blank
