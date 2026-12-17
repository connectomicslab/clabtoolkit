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


def _render(scene, path, window_size=(500, 500), **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        BrainPlotter().plot_scene(
            scene,
            save_path=str(path),
            window_size=window_size,
            colorbar=False,
            **kwargs,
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


def test_direction_camera():
    pl = pv.Plotter(off_screen=True, window_size=(300, 300))
    pl.add_mesh(pv.Sphere(radius=10, center=(5, -3, 2)))
    (settings,) = BrainPlotter._parse_scene_views((-1, 1, 0.8))[1]
    BrainPlotter._set_direction_camera(pl, settings)
    position, focal, up = (np.asarray(v) for v in pl.camera_position)
    np.testing.assert_allclose(focal, (5, -3, 2), atol=1e-3)
    view = (position - focal) / np.linalg.norm(position - focal)
    np.testing.assert_allclose(view, settings["direction"], atol=1e-6)
    np.testing.assert_allclose(up, (0, 0, 1))  # the default up: superior
    pl.close()


def _gray_fraction(img):
    rgb = img[..., :3].astype(int)
    gray = (
        (np.abs(rgb[..., 0] - rgb[..., 1]) < 3)
        & (np.abs(rgb[..., 1] - rgb[..., 2]) < 3)
        & (rgb[..., 0] > 20)
        & (rgb[..., 0] < 235)
    )
    return gray.mean()


def test_direction_views_look_into_the_notch(volume, tmp_path):
    # The notch of a "LAS" cutaway faces the left-anterior-superior side: from there the
    # gray slices show; from the opposite side only the red shell does. The slices are
    # masked to the shell, so they do not stick out of it.
    volume.set_mask(pv.Sphere(radius=19.5, theta_resolution=60, phi_resolution=60))
    at, remove = (0, 0, 0), "LAS"
    scene = volume.cutaway(at, remove) + [
        volume.get_outline_surface("s").clip(at, remove)
    ]
    into = _render(scene, tmp_path / "into.png", views=(-1, 1, 0.8))
    behind = _render(scene, tmp_path / "behind.png", views=(1, -1, -0.8))
    assert _gray_fraction(into) > 0.05
    assert _gray_fraction(behind) < 0.01


def test_transparent_background(volume, tmp_path):
    (face,) = volume.cutaway((0, 0, 0), "S")
    img = _render(
        [face], tmp_path / "clear.png", views="dorsal", transparent_background=True
    )
    assert img.shape[-1] == 4  # RGBA
    corners = img[[0, 0, -1, -1], [0, -1, 0, -1]]
    assert (corners[:, 3] == 0).all()  # the background is transparent
    assert img[250, 250, 3] == 255  # the slice, at the center, is opaque


def test_opaque_background_by_default(volume, tmp_path):
    (face,) = volume.cutaway((0, 0, 0), "S")
    img = _render([face], tmp_path / "opaque.png", views="dorsal")
    assert img.shape[-1] == 3 or (img[..., 3] == 255).all()


def test_scale(volume, tmp_path):
    (face,) = volume.cutaway((0, 0, 0), "S")
    img = _render(
        [face], tmp_path / "scaled.png", window_size=(200, 160), views="dorsal", scale=2
    )
    assert img.shape[:2] == (320, 400)  # rows, columns: window_size x 2
