"""Tests for the Volume and ImageSlice classes of volumetools."""

import warnings

import nibabel as nib
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from clabtoolkit.surfacetools import Surface  # noqa: E402
from clabtoolkit.volumetools import (  # noqa: E402
    ImageSlice,
    Volume,
    parse_axis,
    signed_volume,
    surface_to_mesh,
)


@pytest.fixture
def ball():
    """Distance to the center (mm) on a 2 mm grid centered on the origin."""
    x, y, z = np.mgrid[:60, :60, :60]
    data = np.sqrt((x - 30) ** 2 + (y - 30) ** 2 + (z - 30) ** 2).astype(np.float32) * 2
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -60
    return data, affine


def sphere(radius, res=120):
    return pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res)


# --------------------------------------------------------------------------- Volume
def test_load_from_array_nibabel_and_path(ball, tmp_path):
    data, affine = ball
    from_array = Volume(data, affine)
    from_nib = Volume(nib.Nifti1Image(data, affine))
    path = tmp_path / "ball.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), path)
    from_path = Volume(path)

    for vol in (from_array, from_nib, from_path):
        assert vol.shape == (60, 60, 60)
        np.testing.assert_allclose(vol.spacing, 2.0)
        np.testing.assert_allclose(vol.bounds, (-61, 59) * 3)
    assert from_path.name == "ball.nii.gz"
    with pytest.raises(FileNotFoundError):
        Volume(tmp_path / "missing.nii.gz")


def test_sample_in_world_coordinates(ball):
    vol = Volume(*ball)
    values = vol.sample([[0, 0, 0], [10, 0, 0], [0, -20, 0], [500, 0, 0]])
    np.testing.assert_allclose(values, [0, 10, 20, 0], atol=1e-4)


def test_sample_oblique_volume(ball):
    data, affine = ball
    angle = np.deg2rad(30)
    rot = np.eye(4)
    rot[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    vol = Volume(data, rot @ affine)
    assert vol.is_oblique
    # the distance to the center does not depend on the rotation
    np.testing.assert_allclose(vol.sample([[10, 0, 0], [0, 0, 16]]), [10, 16], atol=0.1)


def test_permuted_axes_are_not_oblique():
    affine = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
    assert not Volume(np.zeros((4, 4, 4)), affine).is_oblique


def test_parse_axis():
    assert parse_axis("axial") == parse_axis("z") == parse_axis(2) == 2
    assert parse_axis("Coronal") == 1
    with pytest.raises(ValueError):
        parse_axis("oblique")
    with pytest.raises(ValueError):
        parse_axis(3)


# --------------------------------------------------------------------------- outlines
@pytest.mark.parametrize("radius,height", [(40.0, 0.0), (40.0, 10.0), (20.0, 15.0)])
def test_outline_of_a_sphere_is_a_circle(ball, radius, height):
    vol = Volume(*ball).add_outline(sphere(radius, 200), name="s")
    lines = vol.get_slice("axial", at=height).outlines["s"]["mesh"]
    r = np.linalg.norm(lines.points[:, :2], axis=1)
    np.testing.assert_allclose(r, np.sqrt(radius**2 - height**2), rtol=5e-3)
    np.testing.assert_allclose(lines.points[:, 2], height)


def test_outline_inputs_names_and_colors(ball, tmp_path):
    vol = Volume(*ball)
    mesh = sphere(20)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    surf = Surface(vertices=mesh.points, faces=faces, name="pial")
    path = tmp_path / "white.vtk"
    sphere(25).save(path)

    vol.add_outline(surf)
    vol.add_outline(path)
    vol.add_outline((mesh.points * 1.5, faces), color=[0, 0, 255], width=4)
    vol.add_outline(mesh.scale(0.5), name="small")

    assert vol.list_outlines() == ["pial", "white.vtk", "outline_3", "small"]
    assert vol.get_outline("pial")["color"] == (1.0, 0.0, 0.0)  # first default color
    assert vol.get_outline("outline_3")["color"] == (0.0, 0.0, 1.0)
    assert vol.get_outline("outline_3")["width"] == 4.0

    with pytest.raises(ValueError, match="already exists"):
        vol.add_outline(surf)
    vol.remove_outline(["white.vtk", "small"])
    assert vol.list_outlines() == ["pial", "outline_3"]
    with pytest.raises(KeyError):
        vol.remove_outline("missing")


def test_outline_does_not_modify_the_surface(ball):
    mesh = sphere(20)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    surf = Surface(vertices=mesh.points, faces=faces, name="pial")
    before = surf.mesh.points.copy()
    Volume(*ball).add_outline(surf, space="tkras", cras=(5.0, -3.0, 2.0))
    np.testing.assert_array_equal(surf.mesh.points, before)


def test_tkras_with_cras_values(ball):
    vol = Volume(*ball).add_outline(
        sphere(20), name="s", space="tkras", cras=(5, -3, 2)
    )
    np.testing.assert_allclose(
        vol.get_outline("s")["mesh"].center, (5, -3, 2), atol=1e-3
    )


def test_tkras_uses_the_header_of_freesurfer_images():
    affine = np.array(
        [[-1.0, 0, 0, 130], [0, 0, 1, -100], [0, -1, 0, 140], [0, 0, 0, 1]]
    )
    img = nib.MGHImage(np.zeros((256, 256, 256), dtype=np.float32), affine)
    vol = Volume(img).add_outline(sphere(50), name="s", space="tkras")
    c_ras = img.header.get_vox2ras() @ np.linalg.inv(img.header.get_vox2ras_tkr())
    np.testing.assert_allclose(
        vol.get_outline("s")["mesh"].center, c_ras[:3, 3], atol=1e-3
    )


def test_tkras_without_cras_on_a_nifti_raises(ball):
    with pytest.raises(ValueError, match="cras"):
        Volume(*ball).add_outline(sphere(20), space="tkras")
    with pytest.raises(ValueError, match="space"):
        Volume(*ball).add_outline(sphere(20), space="mni")


def test_surface_outside_the_image_warns(ball):
    with pytest.warns(UserWarning, match="tkras"):
        Volume(*ball).add_outline(sphere(20).translate((0, 300, 0)))


def test_outlines_of_a_region_stay_in_it(ball):
    vol = Volume(*ball).add_outline(sphere(40), name="s")
    sl = vol.get_slice("axial", at=0.0, region=(0, 100, -100, 100, -100, 100))
    assert sl.mesh.bounds[0] >= -1e-6
    assert sl.outlines["s"]["mesh"].bounds[0] >= -1e-6
    assert sl.outlines["s"]["mesh"].n_points > 0


def test_outline_selection_in_get_slice(ball):
    vol = (
        Volume(*ball)
        .add_outline(sphere(30), name="a")
        .add_outline(sphere(20), name="b")
    )
    assert list(vol.get_slice(2, 0.0, outlines=False).outlines) == []
    assert list(vol.get_slice(2, 0.0, outlines=["b"]).outlines) == ["b"]


# --------------------------------------------------------------------------- slices
def test_get_slice_geometry_and_values(ball):
    sl = Volume(*ball, name="ball").get_slice("coronal", at=10.0)
    assert isinstance(sl, ImageSlice)
    assert sl.axis == 1 and sl.at == 10.0
    np.testing.assert_allclose(sl.mesh.points[:, 1], 10.0)
    np.testing.assert_allclose(sl.normal, (0, 1, 0))
    # values: distance to the center (linear interpolation of a smooth field)
    inside = np.all(np.abs(sl.mesh.points) < 50, axis=1)
    expected = np.linalg.norm(sl.mesh.points[inside], axis=1)
    np.testing.assert_allclose(sl.intensity[inside], expected, atol=1.0)
    assert "coronal" in sl.name and not sl.is_empty


def test_slice_outside_the_image_raises(ball):
    vol = Volume(*ball)
    with pytest.raises(ValueError, match="does not cross"):
        vol.get_slice("axial", at=200.0)
    with pytest.raises(ValueError, match="does not cross"):
        vol.get_slice("axial", at=0.0, region=(0, 10, 0, 10, 20, 30))


# --------------------------------------------------------------------------- mask
def test_surface_mask_keeps_the_inside(ball):
    vol = Volume(*ball).set_mask(sphere(30, 60))
    sl = vol.get_slice("axial", at=10.0)
    r = np.linalg.norm(sl.mesh.points[:, :2], axis=1)
    assert r.max() == pytest.approx(np.sqrt(30**2 - 10**2), rel=0.01)
    assert list(sl.mesh.point_data) == ["intensity"]
    assert vol.get_slice("axial", at=10.0, mask=False).mesh.n_points > sl.mesh.n_points


def test_binary_image_mask(ball):
    data, affine = ball
    vol = Volume(data, affine).set_mask((data < 30).astype(np.uint8))
    r = np.linalg.norm(vol.get_slice("axial", at=0.0).mesh.points[:, :2], axis=1)
    assert r.max() == pytest.approx(30, abs=2.5)

    with pytest.raises(ValueError, match="shape"):
        vol.set_mask(np.ones((10, 10, 10)))
    # on another grid, with its affine
    small = np.ones((10, 10, 10))
    vol.set_mask(small, affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    pts = vol.get_slice("axial", at=4.0).mesh.points
    assert pts[:, :2].min() >= -1.0 and pts[:, :2].max() <= 19.0
    vol.clear_mask()
    assert vol.mask is None


def test_open_surface_mask_raises(ball):
    with pytest.raises(ValueError, match="not closed"):
        Volume(*ball).set_mask(sphere(30).clip("x"))


def test_inward_surface_mask_is_flipped(ball):
    inverted = sphere(30, 60).flip_faces()
    assert signed_volume(inverted) < 0
    with pytest.warns(UserWarning, match="inward"):
        vol = Volume(*ball).set_mask(inverted)
    assert signed_volume(vol.mask["mesh"]) > 0
    r = np.linalg.norm(vol.get_slice("axial", at=0.0).mesh.points[:, :2], axis=1)
    assert r.max() == pytest.approx(30, rel=0.01)


def test_copy_keeps_the_original_outlines(ball):
    vol = Volume(*ball).add_outline(sphere(20), name="a")
    other = vol.copy().add_outline(sphere(30), name="b")
    assert vol.list_outlines() == ["a"]
    assert other.list_outlines() == ["a", "b"]


def test_surface_to_mesh_rejects_unknown_types():
    with pytest.raises(TypeError):
        surface_to_mesh(42)
    with pytest.raises(ValueError):
        surface_to_mesh((np.zeros((3, 2)), np.zeros((1, 3))))


def test_no_warning_for_a_surface_inside(ball):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Volume(*ball).add_outline(sphere(20))


# --------------------------------------------------------------------------- FreeSurfer files
def _write_freesurfer_surface(path, mesh, cras):
    volume_info = {
        "head": np.array([2, 0, 20], dtype=np.int32),
        "valid": "1  # volume info valid",
        "filename": "orig.mgz",
        "volume": np.array([256, 256, 256]),
        "voxelsize": np.array([1.0, 1.0, 1.0]),
        "xras": np.array([-1.0, 0.0, 0.0]),
        "yras": np.array([0.0, 0.0, -1.0]),
        "zras": np.array([0.0, 1.0, 0.0]),
        "cras": np.asarray(cras, dtype=float),
    }
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    nib.freesurfer.write_geometry(
        str(path), mesh.points, faces, volume_info=volume_info
    )


def test_freesurfer_cras_of_a_surface_file(tmp_path):
    from clabtoolkit.volumetools import freesurfer_cras

    path = tmp_path / "lh.pial"
    _write_freesurfer_surface(path, sphere(20), (5.0, 18.0, 0.0))
    np.testing.assert_allclose(freesurfer_cras(path), (5, 18, 0))

    other = tmp_path / "sphere.vtk"
    sphere(20).save(other)
    assert freesurfer_cras(other) is None


def test_freesurfer_surface_given_in_scanner_space_warns(ball, tmp_path):
    # a shift of a few cm keeps the surface inside the image: only the header tells
    path = tmp_path / "lh.pial"
    _write_freesurfer_surface(path, sphere(20), (5.0, 18.0, 0.0))
    with pytest.warns(UserWarning, match="tkRAS space.*c_ras = \\(5.0, 18.0, 0.0\\)"):
        Volume(*ball).add_outline(path)


def test_tkras_uses_the_header_of_the_surface_file(ball, tmp_path):
    path = tmp_path / "outer_skin.surf"
    _write_freesurfer_surface(path, sphere(20), (5.0, 18.0, 0.0))
    vol = Volume(*ball).add_outline(path, space="tkras")
    np.testing.assert_allclose(
        vol.get_outline("outer_skin.surf")["mesh"].center, (5, 18, 0), atol=1e-3
    )
    # an explicit cras wins
    vol.add_outline(path, name="given", space="tkras", cras=(1.0, 2.0, 3.0))
    np.testing.assert_allclose(
        vol.get_outline("given")["mesh"].center, (1, 2, 3), atol=1e-3
    )
    # and the mask too
    vol.set_mask(path, space="tkras")
    np.testing.assert_allclose(vol.mask["mesh"].center, (5, 18, 0), atol=1e-3)


def test_freesurfer_surface_with_zero_cras_does_not_warn(ball, tmp_path):
    path = tmp_path / "lh.white"
    _write_freesurfer_surface(path, sphere(20), (0.0, 0.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Volume(*ball).add_outline(path)


# --------------------------------------------------------------------------- cutaway
@pytest.mark.parametrize(
    "remove,axes", [("S", [2]), ("AS", [1, 2]), ("LAS", [0, 1, 2]), ("ipr", [2, 1, 0])]
)
def test_cutaway_faces(ball, remove, axes):
    from clabtoolkit.surfacetools import parse_remove

    vol = Volume(*ball)
    at = np.array([4.0, -6.0, 10.0])
    sides = parse_remove(remove)
    faces = vol.cutaway(at, remove)
    assert [face.axis for face in faces] == axes
    for face in faces:
        assert isinstance(face, ImageSlice) and not face.is_empty
        pts = face.mesh.points
        np.testing.assert_allclose(pts[:, face.axis], at[face.axis])
        # along the other cut axes, the face borders the removed part
        for axis, side in sides.items():
            if axis != face.axis:
                assert np.all((pts[:, axis] - at[axis]) * side >= -1e-6)
        np.testing.assert_allclose(face.intensity, vol.sample(pts), rtol=1e-5)


def test_cutaway_of_an_octant_with_mask_and_outline(ball):
    vol = Volume(*ball).set_mask(sphere(40)).add_outline(sphere(30, 200), name="s")
    faces = vol.cutaway((0, 0, 0), "LAS")
    signs = np.array([-1, 1, 1])
    for face in faces:
        assert np.linalg.norm(face.mesh.points, axis=1).max() <= 40.5
        rim = face.outlines["s"]["mesh"].points
        np.testing.assert_allclose(np.linalg.norm(rim, axis=1), 30, rtol=5e-3)
        others = [a for a in range(3) if a != face.axis]
        assert np.all(rim[:, others] * signs[others] >= -1e-6)  # a quarter circle

    bare = vol.cutaway((0, 0, 0), "LAS", mask=False, outlines=False)
    assert all(face.outlines == {} for face in bare)
    assert np.linalg.norm(bare[0].mesh.points, axis=1).max() > 40.5


def test_cutaway_faces_meet_the_clipped_surfaces(ball):
    vol = Volume(*ball).add_outline(sphere(30, 200), name="s")
    h = 10.0
    (face,) = vol.cutaway((0, 0, h), "S")
    shell = vol.get_outline_surface("s").clip((0, 0, h), "S")
    pts = shell.mesh.points
    assert pts[:, 2].max() == pytest.approx(h)
    edge = pts[np.isclose(pts[:, 2], h)]
    rim = face.outlines["s"]["mesh"].points
    r = np.sqrt(30**2 - h**2)
    np.testing.assert_allclose(np.linalg.norm(edge[:, :2], axis=1), r, rtol=5e-3)
    np.testing.assert_allclose(np.linalg.norm(rim[:, :2], axis=1), r, rtol=5e-3)


def test_cutaway_errors(ball):
    vol = Volume(*ball)
    with pytest.raises(ValueError, match="outside the image along z"):
        vol.cutaway((0, 0, 500), "S")
    vol.cutaway((500, 0, 0), "S")  # x is not cut: no error
    with pytest.raises(ValueError, match="3 coordinates"):
        vol.cutaway((0, 0), "S")
    with pytest.raises(ValueError, match="same axis"):
        vol.cutaway((0, 0, 0), "LR")


def test_get_outline_surface(ball):
    vol = Volume(*ball).add_outline(sphere(30), name="s", color="red")
    surf = vol.get_outline_surface("s")
    assert isinstance(surf, Surface) and surf.name == "s"
    outline = vol.get_outline("s")["mesh"]
    np.testing.assert_allclose(surf.mesh.points, outline.points)
    np.testing.assert_allclose(
        surf.colortables["default"]["color_table"][0, :3], (1, 0, 0)
    )
    surf.mesh.points += 5  # the outline is a separate copy
    np.testing.assert_allclose(vol.get_outline("s")["mesh"].points, outline.points)
    assert np.abs(outline.points).max() < 31
    with pytest.raises(KeyError):
        vol.get_outline_surface("missing")
