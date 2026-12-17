"""
Volumes and the slices extracted from them.

This module holds the :class:`Volume` class, an image with its affine, and the
:class:`ImageSlice` class, a plane of that image sampled in world coordinates (mm).

A volume carries two optional attributes, both stored as surfaces and evaluated on each
slice when it is extracted, never rasterized into voxels:

- **outlines**: surfaces whose intersection with each slice is drawn as a line (for
  example the pial and white surfaces on a T1 image, or BEM surfaces on a FLASH image).
- **mask**: a closed surface (or a binary image) limiting the slices to its inside (for
  example the skin, so the slices are not drawn as black squares around the head).

Examples
--------
>>> from clabtoolkit.volumetools import Volume
>>> vol = Volume("T1.mgz")
>>> vol.add_outline("lh.pial", color="red", space="tkras")
>>> vol.add_outline("lh.white", color="yellow", space="tkras")
>>> axial = vol.get_slice("axial", at=20.0)
>>> axial.outlines["lh.pial"]["mesh"]  # intersection of the pial surface with the slice
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import map_coordinates

from . import surfacetools as cltsurf
from . import visualization_utils as visutils

# Names accepted for the three world axes (x: left-right, y: back-front, z: down-up)
AXIS_NAMES = {
    "sagittal": 0,
    "x": 0,
    "coronal": 1,
    "y": 1,
    "axial": 2,
    "z": 2,
}

# Colors given in turn to the outlines added without a color, chosen to stand out on a
# gray-level image
OUTLINE_COLORS = (
    "red",
    "lime",
    "dodgerblue",
    "yellow",
    "magenta",
    "cyan",
    "orange",
    "white",
)

# Extensions read as images (not as surfaces) when a mask is given as a path
IMAGE_SUFFIXES = (".nii", ".nii.gz", ".mgz", ".mgh", ".img", ".hdr")


####################################################################################################
def parse_axis(axis: str | int) -> int:
    """
    Return the world axis (0: x, 1: y, 2: z) normal to a slice.

    Parameters
    ----------
    axis : str or int
        ``"sagittal"`` / ``"x"`` / 0, ``"coronal"`` / ``"y"`` / 1 or ``"axial"`` / ``"z"`` / 2.

    Returns
    -------
    int
        Index of the world axis.

    Raises
    ------
    ValueError
        If the axis is not one of the accepted names or indices.

    Examples
    --------
    >>> parse_axis("axial")
    2
    """
    if isinstance(axis, str) and axis.lower() in AXIS_NAMES:
        return AXIS_NAMES[axis.lower()]
    if isinstance(axis, (int, np.integer)) and int(axis) in (0, 1, 2):
        return int(axis)
    raise ValueError(
        f"axis must be 'sagittal', 'coronal', 'axial' (or 'x', 'y', 'z', or 0, 1, 2), "
        f"got {axis!r}"
    )


####################################################################################################
def surface_to_mesh(surface: Any) -> tuple[pv.PolyData, str | None]:
    """
    Return a triangulated copy of a surface as a PyVista mesh, with a name for it.

    Parameters
    ----------
    surface : Surface, str, Path, pv.PolyData or tuple
        A :class:`~clabtoolkit.surfacetools.Surface`, the path of a surface file read by
        it (FreeSurfer, GIFTI, VTK...), a PyVista mesh, or a ``(vertices, faces)`` pair.

    Returns
    -------
    mesh : pv.PolyData
        Triangulated copy of the surface. The input is never modified.
    name : str or None
        Name of the surface (its ``name`` attribute, or the file name), None if unknown.

    Raises
    ------
    TypeError
        If the surface is of an unsupported type.
    """
    if isinstance(surface, cltsurf.Surface):
        if surface.mesh is None:
            raise ValueError("The Surface object has no mesh.")
        name = surface.name if surface.name not in (None, "unknown") else None
        if name is None and surface.surf:
            name = Path(str(surface.surf)).name
        mesh = surface.mesh.copy()
    elif isinstance(surface, (str, Path)):
        path = Path(surface)
        if not path.is_file():
            raise FileNotFoundError(f"The surface file does not exist: {path}")
        # Only the geometry is used: an explicit hemisphere skips its detection from the
        # file name, which warns for names such as outer_skin.surf
        mesh = cltsurf.Surface(str(path), hemi="lh").mesh.copy()
        name = path.name
    elif isinstance(surface, pv.PolyData):
        mesh = surface.copy()
        name = None
    elif isinstance(surface, (tuple, list)) and len(surface) == 2:
        vertices = np.asarray(surface[0], dtype=float)
        faces = np.asarray(surface[1], dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have the shape (n_vertices, 3).")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have the shape (n_faces, 3).")
        cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
        mesh = pv.PolyData(vertices, cells)
        name = None
    else:
        raise TypeError(
            "A surface must be a Surface, a path, a pyvista.PolyData or a "
            f"(vertices, faces) pair, got {type(surface)}"
        )

    # Only the geometry is needed: the maps of the surface are dropped
    mesh.clear_data()
    return mesh.triangulate(), name


####################################################################################################
def freesurfer_cras(path: str | Path) -> np.ndarray | None:
    """
    c_ras stored in the header of a FreeSurfer surface file.

    FreeSurfer surfaces (``lh.pial``, ``lh.white``, BEM ``*.surf``...) are in tkRAS space and
    usually record the c_ras of the volume they were made from: the shift from tkRAS to
    the scanner space of that volume.

    Parameters
    ----------
    path : str or Path
        Surface file.

    Returns
    -------
    np.ndarray or None
        The 3 c_ras values, or None if the file is not a FreeSurfer surface or has no
        valid volume information.

    Examples
    --------
    >>> freesurfer_cras("bert/surf/lh.pial")
    array([ 5.39971924, 18.        ,  0.        ])
    """
    try:
        _, _, meta = nib.freesurfer.read_geometry(str(path), read_metadata=True)
    except Exception:
        return None
    cras = meta.get("cras")
    if cras is None or not str(meta.get("valid", "")).strip().startswith("1"):
        return None
    return np.asarray(cras, dtype=float)


####################################################################################################
def signed_volume(mesh: pv.PolyData) -> float:
    """
    Signed volume enclosed by a closed triangulated surface (mm³ for a mesh in mm).

    It is positive when the faces are oriented with their normals pointing outward, and
    negative when they point inward.

    Parameters
    ----------
    mesh : pv.PolyData
        Closed triangulated surface.

    Returns
    -------
    float
        Signed volume.

    Examples
    --------
    >>> signed_volume(pv.Sphere(radius=1.0)) > 0
    True
    """
    faces = mesh.triangulate().faces.reshape(-1, 4)[:, 1:]
    v0, v1, v2 = (mesh.points[faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############                              Volume class                                  ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class Volume:
    """
    A 3D image with its affine, its outlines and its mask.

    The data stay on their original grid: positions are always given in world
    coordinates (mm), and the image is sampled there with :meth:`sample`, so oblique
    images are handled exactly.

    Parameters
    ----------
    source : str, Path, nibabel image or np.ndarray
        Image file (any format read by nibabel), nibabel image or 3D array. Only the first
        volume of a 4D image is used.
    affine : np.ndarray, optional
        Voxel-to-world affine, only used when ``source`` is an array. Default: identity.
    name : str, optional
        Name of the volume. Default: the file name, or ``"volume"``.

    Attributes
    ----------
    data : np.ndarray
        Image values (float32, 3D).
    affine : np.ndarray
        Voxel-to-world (scanner RAS, mm) affine.
    name : str
        Name of the volume.

    Examples
    --------
    >>> vol = Volume("T1.nii.gz")
    >>> vol.add_outline("lh.pial", color="red", space="tkras", cras=(5.3, 18.2, -7.1))
    >>> vol.set_mask("outer_skin.surf", space="tkras", cras=(5.3, 18.2, -7.1))
    >>> axial = vol.get_slice("axial", at=20.0)
    """

    def __init__(
        self,
        source: str | Path | nib.spatialimages.SpatialImage | np.ndarray,
        affine: np.ndarray | None = None,
        name: str | None = None,
    ):
        self._tkr_to_scanner = None

        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"The image file does not exist: {path}")
            default_name = path.name
            source = nib.load(str(path))
        else:
            default_name = "volume"

        # FreeSurfer images (.mgz, .mgh) know the shift from their surface space (tkRAS)
        # to the scanner space, so their surfaces can be converted without a cras
        if isinstance(source, nib.spatialimages.SpatialImage):
            header = source.header
            if hasattr(header, "get_vox2ras_tkr"):
                self._tkr_to_scanner = header.get_vox2ras() @ np.linalg.inv(
                    header.get_vox2ras_tkr()
                )

        img = visutils.ortho_load_image(source, affine)
        self.data = np.asanyarray(img.dataobj)
        self.affine = np.asarray(img.affine, dtype=float)
        self._inv_affine = np.linalg.inv(self.affine)
        self.name = default_name if name is None else str(name)

        self._outlines: dict[str, dict[str, Any]] = {}
        self._mask: dict[str, Any] | None = None
        self._clim: tuple[float, float] | None = None

    def __repr__(self) -> str:
        return (
            f"Volume(name={self.name!r}, shape={self.shape}, "
            f"spacing={tuple(round(float(s), 3) for s in self.spacing)}, "
            f"outlines={self.list_outlines()}, mask={self._mask is not None})"
        )

    def copy(self) -> Volume:
        """
        Copy of the volume with its own lists of outlines and mask.

        The image data and the meshes are shared (they are never modified in place), so
        the copy is cheap; adding or removing outlines on it leaves the original unchanged.
        """
        new = Volume.__new__(Volume)
        new.__dict__.update(self.__dict__)
        new._outlines = dict(self._outlines)
        new._mask = None if self._mask is None else dict(self._mask)
        return new

    ################################################################################################
    # Geometry
    ################################################################################################
    @property
    def shape(self) -> tuple[int, int, int]:
        """Number of voxels along the three voxel axes."""
        return tuple(int(n) for n in self.data.shape)

    @property
    def spacing(self) -> np.ndarray:
        """Voxel size (mm) along the three voxel axes."""
        return np.sqrt((self.affine[:3, :3] ** 2).sum(axis=0))

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        """World bounding box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of the voxels."""
        n = np.array(self.shape) - 0.5
        corners = np.array(
            [
                [i, j, k, 1.0]
                for i in (-0.5, n[0])
                for j in (-0.5, n[1])
                for k in (-0.5, n[2])
            ]
        )
        world = (self.affine @ corners.T).T[:, :3]
        lo, hi = world.min(axis=0), world.max(axis=0)
        return tuple(float(v) for v in (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))

    @property
    def is_oblique(self) -> bool:
        """Whether the voxel axes are rotated relative to the world axes."""
        lin = np.abs(self.affine[:3, :3])
        # A permutation of the axes (e.g. LIA images) has 3 non-zero entries: not oblique
        return bool((lin > 1e-3 * lin.max()).sum() > 3)

    @property
    def clim(self) -> tuple[float, float]:
        """Default intensity window: 0.5 and 99.5 percentiles of the non-zero voxels."""
        if self._clim is None:
            self._clim = visutils.ortho_default_clim(self.data)
        return self._clim

    def world_to_voxel(self, points: np.ndarray) -> np.ndarray:
        """Continuous voxel coordinates of world positions (mm), shape (n, 3)."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return points @ self._inv_affine[:3, :3].T + self._inv_affine[:3, 3]

    def sample(
        self, points: np.ndarray, order: int = 1, fill_value: float = 0.0
    ) -> np.ndarray:
        """
        Values of the image at world positions.

        Parameters
        ----------
        points : np.ndarray
            World positions (mm), shape (n, 3).
        order : int, default 1
            Interpolation order (0: nearest neighbor, 1: linear, up to 5).
        fill_value : float, default 0.0
            Value returned outside the image.

        Returns
        -------
        np.ndarray
            One value per position, shape (n,).
        """
        ijk = self.world_to_voxel(points)
        return map_coordinates(
            self.data, ijk.T, order=order, mode="constant", cval=fill_value
        )

    ################################################################################################
    # Frames
    ################################################################################################
    def _prepare_surface(
        self, surface: Any, space: str, cras: Any, what: str
    ) -> tuple[pv.PolyData, str | None]:
        """Copy of a surface in the scanner space of the volume, with its name."""
        mesh, name = surface_to_mesh(surface)
        # The header of a FreeSurfer surface file gives its c_ras (not used for Surface
        # objects, which may have been moved since they were read)
        file_cras = (
            freesurfer_cras(surface) if isinstance(surface, (str, Path)) else None
        )
        what = what.format(name=f" {name!r}" if name else "")
        return self._to_scanner(mesh, space, cras, what, file_cras), name

    def _to_scanner(
        self,
        mesh: pv.PolyData,
        space: str,
        cras: Any,
        what: str,
        file_cras: np.ndarray | None = None,
    ) -> pv.PolyData:
        """Move a mesh (a copy) from ``space`` to the scanner space of the volume."""
        if space not in ("scanner", "tkras"):
            raise ValueError(f"space must be 'scanner' or 'tkras', got {space!r}")

        if space == "scanner" and file_cras is not None and np.abs(file_cras).max() > 1:
            warnings.warn(
                f"The {what} is a FreeSurfer surface in tkRAS space: its header gives "
                f"c_ras = ({', '.join(f'{v:.1f}' for v in file_cras)}), so it is shifted "
                "by that much from the image. Use space='tkras'.",
                stacklevel=4,
            )
            return mesh

        if space == "tkras":
            # given > header of a FreeSurfer image > header of the surface file
            if cras is None:
                cras = self._tkr_to_scanner
            if cras is None:
                cras = file_cras
            if cras is None:
                raise ValueError(
                    f"The {what} is in tkRAS space, but neither the volume (not a "
                    "FreeSurfer .mgz/.mgh image) nor the surface (no c_ras in its "
                    "header) gives the shift to the scanner space: give 'cras' (a "
                    "talairach.lta file, the 3 c_ras values or a 4x4 matrix)."
                )
            tmp = cltsurf.Surface()
            tmp.mesh = mesh
            tmp.apply_cras(cras)
            mesh = tmp.mesh

        # A surface in the wrong space is shifted by the c_ras, often by several cm: it
        # must not go unnoticed
        lo = np.array(self.bounds[0::2])
        hi = np.array(self.bounds[1::2])
        inside = np.all((mesh.points >= lo) & (mesh.points <= hi), axis=1).mean()
        if inside < 0.5:
            hint = (
                " Is it in tkRAS space (FreeSurfer surfaces)? Use space='tkras'."
                if space == "scanner"
                else " Check the space and the cras."
            )
            warnings.warn(
                f"Only {inside:.0%} of the {what} lies inside the image.{hint}",
                stacklevel=4,
            )
        return mesh

    ################################################################################################
    # Outlines
    ################################################################################################
    def add_outline(
        self,
        surface: Any,
        name: str | None = None,
        color: Any = None,
        width: float = 2.0,
        space: str = "scanner",
        cras: Any = None,
    ) -> Volume:
        """
        Add a surface whose intersection with each slice is drawn as a line.

        The surface is copied: the object given is never modified.

        Parameters
        ----------
        surface : Surface, str, Path, pv.PolyData or tuple
            Surface object, surface file, PyVista mesh or ``(vertices, faces)`` pair.
        name : str, optional
            Name of the outline. Default: the name of the surface or its file name.
        color : str or sequence, optional
            Color name, hex string, or RGB in 0-1 or 0-255. Default: the next color of
            a list chosen to stand out on gray-level images.
        width : float, default 2.0
            Line width (pixels).
        space : {"scanner", "tkras"}, default "scanner"
            Space of the surface. FreeSurfer surfaces (pial, white, BEM ``*.surf``) are in
            tkRAS space and must be shifted to the scanner space of the image.
        cras : str, Path or array, optional
            For ``space="tkras"``: a ``talairach.lta`` file, the 3 c_ras values or a 4x4
            matrix (see :meth:`Surface.apply_cras`). Not needed for FreeSurfer images
            (.mgz/.mgh), which carry it, nor for FreeSurfer surface files given as a path,
            whose header usually records it.

        Returns
        -------
        Volume
            The volume itself, so the calls can be chained.

        Raises
        ------
        ValueError
            If an outline with the same name exists, or the space cannot be converted.

        Warns
        -----
        UserWarning
            If the surface is a FreeSurfer surface file (whose header records a c_ras)
            given with ``space="scanner"``, or if most of the surface lies outside the
            image: both usually mean a wrong space.
        """
        if width <= 0:
            raise ValueError("width must be positive.")
        if name is not None and str(name) in self._outlines:
            raise ValueError(
                f"An outline named {str(name)!r} already exists: give another name."
            )
        mesh, default_name = self._prepare_surface(
            surface, space, cras, "surface{name}"
        )
        if name is None:
            name = default_name or f"outline_{len(self._outlines) + 1}"
            if name in self._outlines:
                raise ValueError(
                    f"An outline named {name!r} already exists: give another name."
                )
        name = str(name)
        if color is None:
            color = OUTLINE_COLORS[len(self._outlines) % len(OUTLINE_COLORS)]
        self._outlines[name] = {
            "mesh": mesh,
            "color": visutils.ortho_to_rgb01(color),
            "width": float(width),
        }
        return self

    def list_outlines(self) -> list[str]:
        """Names of the outlines, in the order they were added."""
        return list(self._outlines)

    def get_outline(self, name: str) -> dict[str, Any]:
        """
        Settings of an outline: ``{"mesh": pv.PolyData, "color": (r, g, b), "width": float}``.

        The mesh is in the scanner space of the volume.
        """
        if name not in self._outlines:
            raise KeyError(
                f"No outline named {name!r}. Outlines: {self.list_outlines()}"
            )
        return self._outlines[name]

    def get_outline_surface(self, name: str) -> cltsurf.Surface:
        """
        The surface of an outline, as a :class:`~clabtoolkit.surfacetools.Surface`.

        The surface is in the scanner space of the volume (converted from tkRAS when the
        outline was added with ``space="tkras"``), so it lines up with the slices of the
        volume, and it has the color of the outline. Meant for cutaway figures: clip it
        with :meth:`Surface.clip <clabtoolkit.surfacetools.Surface.clip>` at the same
        point as :meth:`cutaway`.

        Parameters
        ----------
        name : str
            Name of the outline.

        Returns
        -------
        Surface
            A copy: changing it does not change the outline.

        Raises
        ------
        KeyError
            If there is no outline with this name.

        Examples
        --------
        >>> shell = vol.get_outline_surface("lh.pial").clip((0, 10, 20), "LAS")
        """
        settings = self.get_outline(name)
        surface = cltsurf.Surface(name=name)
        # load_from_mesh copies the mesh, so the outline is not modified
        surface.load_from_mesh(settings["mesh"], color=settings["color"])
        return surface

    def remove_outline(self, name: str | list[str]) -> Volume:
        """Remove one or several outlines by name."""
        names = [name] if isinstance(name, str) else list(name)
        for n in names:
            self.get_outline(n)  # raises a clear error for unknown names
        for n in names:
            del self._outlines[n]
        return self

    ################################################################################################
    # Mask
    ################################################################################################
    def set_mask(
        self,
        mask: Any,
        space: str = "scanner",
        cras: Any = None,
        affine: np.ndarray | None = None,
    ) -> Volume:
        """
        Limit the slices to the inside of a closed surface or of a binary image.

        The mask is evaluated on each slice when it is extracted: a surface gives an exact
        edge, a binary image an edge interpolated on its own grid.

        Parameters
        ----------
        mask : Surface, str, Path, pv.PolyData, tuple, nibabel image or np.ndarray
            A **closed** surface (as in :meth:`add_outline`), or a binary image (file,
            nibabel image or array; any non-zero value is inside). A path is read as an
            image when its extension is an image one (.nii, .nii.gz, .mgz...), otherwise
            as a surface.
        space, cras
            Space of a surface mask, as in :meth:`add_outline`.
        affine : np.ndarray, optional
            Affine of an array mask. Default: the affine of the volume (the array must
            then have the shape of the volume).

        Returns
        -------
        Volume
            The volume itself.

        Raises
        ------
        ValueError
            If the surface has holes (it does not enclose a region; fill them with
            ``pyvista.PolyData.fill_holes`` or give a binary image instead), or if an array
            mask without affine does not have the shape of the volume.

        Warns
        -----
        UserWarning
            If the faces of the surface are oriented inward: they are flipped (on the copy).

        Notes
        -----
        Self-intersecting surfaces are not detected; the mask may then have holes.
        """
        is_image_path = isinstance(mask, (str, Path)) and str(mask).lower().endswith(
            IMAGE_SUFFIXES
        )
        if (
            isinstance(mask, (nib.spatialimages.SpatialImage, np.ndarray))
            or is_image_path
        ):
            self._mask = {"kind": "image", "volume": self._mask_volume(mask, affine)}
            return self

        mesh, name = self._prepare_surface(mask, space, cras, "mask surface{name}")
        what = f"mask surface {name!r}" if name else "mask surface"
        mesh = mesh.clean()
        if mesh.n_open_edges > 0:
            raise ValueError(
                f"The {what} is not closed ({mesh.n_open_edges} open edges), so it does "
                "not enclose a region. Fill its holes (pyvista.PolyData.fill_holes) or "
                "give a binary image as the mask."
            )
        if signed_volume(mesh) < 0:
            warnings.warn(
                f"The faces of the {what} point inward: they were flipped.",
                stacklevel=2,
            )
            mesh = mesh.flip_faces()
        self._mask = {"kind": "surface", "mesh": mesh}
        return self

    def _mask_volume(self, mask: Any, affine: np.ndarray | None) -> Volume:
        """Binary mask as a Volume of 0/1 values."""
        if isinstance(mask, np.ndarray) and affine is None:
            if mask.shape[:3] != self.shape:
                raise ValueError(
                    f"The mask array has the shape {mask.shape} but the volume has the "
                    f"shape {self.shape}: give its affine."
                )
            affine = self.affine
        mask_vol = Volume(mask, affine=affine, name="mask")
        mask_vol.data = (mask_vol.data != 0).astype(np.float32)
        return mask_vol

    def clear_mask(self) -> Volume:
        """Remove the mask."""
        self._mask = None
        return self

    @property
    def mask(self) -> dict[str, Any] | None:
        """The mask: ``{"kind": "surface", "mesh": ...}``, ``{"kind": "image", "volume": ...}`` or None."""
        return self._mask

    ################################################################################################
    # Slices
    ################################################################################################
    def get_slice(
        self,
        axis: str | int,
        at: float,
        region: tuple | None = None,
        mask: bool = True,
        outlines: bool | list[str] = True,
    ) -> ImageSlice:
        """
        Extract a slice normal to a world axis.

        The slice is sampled on a regular grid of the plane, with the smallest voxel size
        of the volume, and linear interpolation.

        Parameters
        ----------
        axis : str or int
            ``"axial"``, ``"coronal"`` or ``"sagittal"`` (or ``"z"``, ``"y"``, ``"x"``, or 2, 1, 0).
        at : float
            Position of the slice along ``axis`` (mm, world coordinates).
        region : tuple, optional
            Box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` (mm) limiting the slice and its
            outlines, for example to one face of a cutaway. Default: the whole image.
        mask : bool, default True
            Apply the mask of the volume, when it has one.
        outlines : bool or list of str, default True
            Intersect the outlines of the volume with the slice: all of them (True), none
            (False), or the ones named.

        Returns
        -------
        ImageSlice

        Raises
        ------
        ValueError
            If the slice does not cross the image (or the region).
        """
        axis = parse_axis(axis)
        at = float(at)
        lo = np.array(self.bounds[0::2])
        hi = np.array(self.bounds[1::2])
        if region is not None:
            region = tuple(float(v) for v in region)
            if len(region) != 6:
                raise ValueError("region must be (xmin, xmax, ymin, ymax, zmin, zmax).")
            lo = np.maximum(lo, region[0::2])
            hi = np.minimum(hi, region[1::2])
        if not lo[axis] <= at <= hi[axis] or np.any(hi <= lo):
            raise ValueError(
                f"The slice at {at} mm along {'xyz'[axis]} does not cross the image"
                + (" in the region." if region is not None else ".")
            )

        # Regular grid of the plane, with the smallest voxel size
        step = float(self.spacing.min())
        b, c = visutils.ORTHO_PLANE_AXES[axis]
        n_b = max(int(np.ceil((hi[b] - lo[b]) / step)), 1)
        n_c = max(int(np.ceil((hi[c] - lo[c]) / step)), 1)
        dims = [1, 1, 1]
        dims[b], dims[c] = n_b + 1, n_c + 1
        spacing = [1.0, 1.0, 1.0]
        spacing[b] = (hi[b] - lo[b]) / n_b
        spacing[c] = (hi[c] - lo[c]) / n_c
        origin = lo.copy()
        origin[axis] = at
        plane = pv.ImageData(dimensions=dims, spacing=spacing, origin=origin)
        plane = plane.cast_to_unstructured_grid().extract_surface(algorithm=None)
        plane.point_data["intensity"] = self.sample(plane.points).astype(np.float32)

        if mask and self._mask is not None:
            plane = self._apply_mask(plane)

        normal = np.zeros(3)
        normal[axis] = 1.0
        slice_origin = (lo + hi) / 2
        slice_origin[axis] = at

        names = (
            self.list_outlines()
            if outlines is True
            else [] if outlines is False else list(outlines)
        )
        cut_outlines = {}
        for n in names:
            settings = self.get_outline(n)
            lines = settings["mesh"].slice(normal=normal, origin=slice_origin)
            if region is not None and lines.n_points:
                lines = lines.clip_box(
                    (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), invert=False
                ).extract_surface(algorithm=None)
            cut_outlines[n] = {
                "mesh": lines,
                "color": settings["color"],
                "width": settings["width"],
            }

        return ImageSlice(
            mesh=plane,
            axis=axis,
            at=at,
            bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]),
            outlines=cut_outlines,
            clim=self.clim,
            name=f"{self.name} {visutils.ORTHO_VIEW_NAMES[axis].lower()} {at:g} mm",
        )

    def cutaway(
        self,
        at: tuple[float, float, float] | np.ndarray,
        remove: str,
        mask: bool = True,
        outlines: bool | list[str] = True,
    ) -> list[ImageSlice]:
        """
        Slices lining the faces of a cut, for cutaway figures.

        A part of the head is cut away beyond the point ``at`` (see
        :meth:`Surface.clip <clabtoolkit.surfacetools.Surface.clip>`, which cuts the
        surfaces the same way): the image is shown on each face of the cut. There is one
        face per letter of ``remove``, on the plane through ``at`` normal to that axis,
        limited to the part bordering the removed region: a whole slice for one letter
        (``"S"``: the top is removed, the axial slice shows), half slices for two
        (``"AS"``), quarter slices for three (``"LAS"``: an octant is removed, three
        quarter slices form the faces of the notch).

        Parameters
        ----------
        at : tuple of 3 floats or np.ndarray
            Point (mm, world coordinates) through which the cutting planes pass. It must
            lie in the image along the axes named in ``remove``.
        remove : str
            One to three letters among R/L (x), A/P (y) and S/I (z), case-insensitive,
            at most one per axis: each removes the side of its plane in that direction.
        mask : bool, default True
            Apply the mask of the volume, when it has one.
        outlines : bool or list of str, default True
            Intersect the outlines of the volume with the faces: all of them (True),
            none (False), or the ones named.

        Returns
        -------
        list of ImageSlice
            One slice per letter, in the order of the letters. A slice left empty by
            the mask is kept (its ``is_empty`` is True).

        Raises
        ------
        ValueError
            If ``remove`` is not valid, ``at`` does not have 3 values, or ``at`` lies
            outside the image along a cut axis.

        Examples
        --------
        >>> at, remove = (0, 10, 20), "LAS"
        >>> faces = vol.cutaway(at, remove)              # 3 quarter slices
        >>> shells = [vol.get_outline_surface(n).clip(at, remove)
        ...           for n in vol.list_outlines()]      # the surfaces, cut the same way
        """
        at = np.asarray(at, dtype=float).ravel()
        if at.size != 3:
            raise ValueError("at must be a point with 3 coordinates (x, y, z) in mm.")
        sides = cltsurf.parse_remove(remove)
        bounds = self.bounds
        for axis in sides:
            lo, hi = bounds[2 * axis], bounds[2 * axis + 1]
            if not lo <= at[axis] <= hi:
                raise ValueError(
                    f"at[{axis}] = {at[axis]:g} mm is outside the image along "
                    f"{'xyz'[axis]} ({lo:g} to {hi:g} mm): the cut would not cross it."
                )

        # The same box as Surface.clip, so the faces and the cut surfaces meet exactly
        box = cltsurf.cut_box(at, remove, bounds)
        return [
            self.get_slice(axis, at[axis], region=box, mask=mask, outlines=outlines)
            for axis in sides
        ]

    def _apply_mask(self, plane: pv.PolyData) -> pv.PolyData:
        """Keep the part of a plane inside the mask."""
        if self._mask["kind"] == "surface":
            plane = plane.compute_implicit_distance(self._mask["mesh"])
            plane = plane.clip_scalar(
                scalars="implicit_distance", value=0.0, invert=True
            )
            name = "implicit_distance"
        else:
            plane.point_data["mask"] = self._mask["volume"].sample(plane.points)
            plane = plane.clip_scalar(scalars="mask", value=0.5, invert=False)
            name = "mask"
        if not isinstance(plane, pv.PolyData):
            plane = plane.extract_surface(algorithm=None)
        plane.point_data.remove(name)
        return plane


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############                             ImageSlice class                               ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class ImageSlice:
    """
    A plane of a volume, sampled in world coordinates, with its outlines.

    Slices are made by :meth:`Volume.get_slice`; they are meant for display.

    Attributes
    ----------
    mesh : pv.PolyData
        The plane (cut to the mask and region), with the image values in the point
        data ``"intensity"``.
    axis : int
        World axis normal to the slice (0: x, sagittal; 1: y, coronal; 2: z, axial).
    at : float
        Position of the slice along ``axis`` (mm).
    bounds : tuple of float
        Box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` the slice was limited to.
    outlines : dict
        Intersection of each outline with the slice:
        ``{name: {"mesh": pv.PolyData (lines), "color": (r, g, b), "width": float}}``.
    clim : tuple of float
        Default intensity window of the volume.
    name : str
        Name of the slice.
    """

    def __init__(
        self,
        mesh: pv.PolyData,
        axis: int,
        at: float,
        bounds: tuple,
        outlines: dict[str, dict[str, Any]],
        clim: tuple[float, float],
        name: str = "slice",
    ):
        self.mesh = mesh
        self.axis = int(axis)
        self.at = float(at)
        self.bounds = tuple(float(v) for v in bounds)
        self.outlines = outlines
        self.clim = tuple(clim)
        self.name = name

    def __repr__(self) -> str:
        return (
            f"ImageSlice(name={self.name!r}, axis={'xyz'[self.axis]}, at={self.at:g}, "
            f"n_points={self.mesh.n_points}, outlines={list(self.outlines)})"
        )

    @property
    def normal(self) -> np.ndarray:
        """Unit normal of the slice (along +axis)."""
        normal = np.zeros(3)
        normal[self.axis] = 1.0
        return normal

    @property
    def origin(self) -> np.ndarray:
        """Center of the slice's bounding box, on the plane."""
        origin = np.array(
            [(self.bounds[2 * i] + self.bounds[2 * i + 1]) / 2 for i in range(3)]
        )
        origin[self.axis] = self.at
        return origin

    @property
    def intensity(self) -> np.ndarray:
        """Image values at the points of the slice."""
        return np.asarray(self.mesh.point_data["intensity"])

    @property
    def is_empty(self) -> bool:
        """Whether nothing is left of the plane (e.g. fully outside the mask)."""
        return self.mesh.n_points == 0
