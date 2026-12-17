"""The surfacetools module provides advanced brain surface mesh processing and
visualization capabilities using PyVista for 3D rendering and FreeSurfer surface
format support.
"""

import copy
import os
import warnings
from pathlib import Path
from typing import Union

import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import colorstools as cltcol

# Importing local modules
from . import freesurfertools as cltfree
from . import misctools as cltmisc


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############                Section 1: Class and methods work with meshes               ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class Surface:
    """
    Comprehensive class for loading and visualizing brain surface data.

    Provides interface for working with brain surface geometries including loading
    from files or arrays, managing scalar maps and parcellations, and creating
    visualizations using PyVista. Supports FreeSurfer and other surface formats.

    Attributes
    ----------
    name : str
        Name identifying the surface. It is always defined and defaults to
        'unknown'.

    surf : str or None
        Path to surface file if loaded from file.

    mesh : pv.PolyData
        PyVista mesh object containing surface geometry and data.

    hemi : str
        Hemisphere designation ('lh', 'rh', or 'unknown').

    colortables : dict
        Dictionary storing color table information for parcellations.

    volume_info : dict or None
        Geometry of the volume a FreeSurfer surface was created from, as stored in
        the surface file. It is written back by :meth:`export_to_freesurfer`, so
        FreeSurfer tools can place the surface (stored in tkregister RAS) in scanner
        space. None if the surface does not come from a FreeSurfer file.

    Examples
    --------
    >>> # Load from FreeSurfer surface file
    >>> surface = Surface('lh.pial')
    >>>
    >>> # Create from vertex/face arrays
    >>> surface = Surface(vertices=verts, faces=faces, hemi='lh')
    >>>
    >>> # Load scalar data and parcellations
    >>> surface.load_scalar_maps('thickness.mgh', 'thickness')
    >>> surface.load_annotation('lh.aparc.annot', 'aparc')
    """

    # PyVista generators available to :meth:`simulate_surface`. Every mesh is
    # triangulated before being turned into a Surface.
    SIMULATED_SHAPES: dict = {
        "sphere": pv.Sphere,
        "icosphere": pv.Icosphere,
        "cube": pv.Cube,
        "box": pv.Box,
        "arrow": pv.Arrow,
        "cone": pv.Cone,
        "cylinder": pv.Cylinder,
        "disc": pv.Disc,
        "plane": pv.Plane,
        "torus": pv.ParametricTorus,
        "ellipsoid": pv.ParametricEllipsoid,
        "capsule": pv.Capsule,
        "pyramid": pv.Pyramid,
        "tetrahedron": pv.Tetrahedron,
        "octahedron": pv.Octahedron,
        "icosahedron": pv.Icosahedron,
        "dodecahedron": pv.Dodecahedron,
    }

    # Presets used by :meth:`simulate_map` to generate plausible vertex-wise maps,
    # as (mean, standard deviation, clipping range) in the usual units of each
    # measurement. Names that match none of these keys get a standardized field.
    SIMULATED_MAP_PRESETS: dict[str, tuple] = {
        "thickness": (2.5, 0.5, (0.5, 5.0)),  # mm
        "curv": (0.0, 0.15, (-1.0, 1.0)),  # 1/mm
        "sulc": (0.0, 4.0, (-15.0, 15.0)),  # mm
        "area": (0.7, 0.25, (0.05, 3.0)),  # mm^2
        "volume": (1.8, 0.6, (0.1, 8.0)),  # mm^3
        "myelin": (1.4, 0.25, (0.5, 3.0)),  # a.u.
    }

    # File extensions read by PyVista in :meth:`load_from_file`.
    PYVISTA_EXTENSIONS: tuple = (".vtk", ".vtp", ".ply", ".obj", ".stl")

    ##############################################################################################
    def __init__(
        self,
        surface_file: str | Path = None,
        vertices: np.ndarray = None,
        faces: np.ndarray = None,
        color: str | np.ndarray = "#f0f0f0",
        alpha: float = 1.0,
        hemi: str = None,
        name: str = "unknown",
    ) -> None:
        """
        Initialize Surface object from file, arrays, or create empty instance.

        Parameters
        ----------
        surface_file : str or Path, optional
            Path to surface file (FreeSurfer .pial, .white, .inflated). Default is None.

        vertices : np.ndarray, optional
            Vertex coordinates array with shape (n_vertices, 3). Default is None.

        faces : np.ndarray, optional
            Face connectivity array with shape (n_faces, 3). Default is None.

        color : str or np.ndarray, optional
            Color for the surface mesh. Can be a hex color string (e.g., '#f0f0f0')
            or an RGB array in [0, 1] or [0, 255] range. Default is '#f0f0f0'.

        alpha : float, optional
            Alpha transparency value in [0, 1] for the surface color. Default is 1.0 (opaque).

        hemi : str, optional
            Hemisphere designation ('lh' or 'rh'). Auto-detected from filename
            if None. Default is None.

        name : str, optional
            Name identifying the surface. It is stored in the ``name`` attribute
            and used by :meth:`get_info`. Default is 'unknown'.

        Raises
        ------
        ValueError
            If both surface_file and vertices/faces are provided, or if only
            one of vertices/faces is provided.
        FileNotFoundError
            If surface file doesn't exist.

        Examples
        --------
        >>> # Load from file with auto-detection
        >>> surface = Surface('lh.pial')
        >>>
        >>> # Create from arrays
        >>> vertices = np.random.rand(100, 3)
        >>> faces = np.array([[0, 1, 2], [1, 2, 3]])
        >>> surface = Surface(vertices=vertices, faces=faces, hemi='lh')
        >>>
        >>> # Create empty instance
        >>> surface = Surface()
        """

        # Initialize attributes to None (empty instance)
        self.name = "unknown" if name is None else str(name)
        self.surf = None
        self.mesh = None
        self.hemi = None
        self.active_scalar = "default"
        self.colortables: dict[str, dict] = {}
        self.volume_info = None

        # Create the default colortable for the surface

        # Set the colortable for the surface
        # Validate alpha value
        if isinstance(alpha, int):
            alpha = float(alpha)

        # If the alpha is not in the range [0, 1], raise an error
        if not (0 <= alpha <= 1):
            raise ValueError(f"Alpha value must be in the range [0, 1], got {alpha}")

        color = cltcol.harmonize_colors(color, output_format="rgb")

        tmp_ctable = cltcol.colors_to_table(colors=color, alpha_values=alpha)
        tmp_ctable[:, :3] = tmp_ctable[:, :3] / 255  # Ensure colors are between 0 and 1

        # Store parcellation information in organized structure
        self.colortables["default"] = {
            "names": ["default"],
            "color_table": tmp_ctable,
            "lookup_table": None,  # Will be populated by _create_parcellation_colortable if needed
        }

        # Validate input parameters
        if surface_file is not None and (vertices is not None or faces is not None):
            raise ValueError("Cannot specify both surface_file and vertices/faces")

        if vertices is not None and faces is None:
            raise ValueError("If vertices are provided, faces must also be provided")

        if faces is not None and vertices is None:
            raise ValueError("If faces are provided, vertices must also be provided")

        # Load data if provided
        if surface_file is not None:
            if isinstance(surface_file, Path):
                surface_file = str(surface_file)

            if isinstance(surface_file, str):
                if not os.path.isfile(surface_file):
                    raise FileNotFoundError(f"Surface file not found: {surface_file}")

                self.surf = surface_file
                self.load_from_file(surface_file, color, alpha, hemi)

            elif isinstance(surface_file, pv.PolyData):
                self.load_from_mesh(surface_file, color, alpha, hemi)

        elif vertices is not None and faces is not None:
            self.load_from_arrays(vertices, faces, color, alpha, hemi=hemi)

    ################################################################################################
    def load_from_file(
        self,
        surface_file: str | Path,
        color: str | np.ndarray = "#f0f0f0",
        alpha: np.float32 = 1.0,
        hemi: str = None,
    ) -> None:
        """
        Load surface geometry from a FreeSurfer, GIFTI, VTK, PLY, OBJ or STL file.

        Parameters
        ----------
        surface_file : str or Path
            Path to surface file. Supported formats are FreeSurfer geometry
            (e.g., .pial, .white, .inflated), GIFTI (.gii, .surf.gii), and
            VTK/PLY/OBJ/STL (.vtk, .vtp, .ply, .obj, .stl).

        color : str or np.ndarray, optional
            Color for the surface mesh. Can be a hex color string (e.g., '#f0f0f0')
            or an RGB array in [0, 1] or [0, 255] range. Default is '#f0f0f0'.

        alpha : float, optional
            Alpha transparency value in [0, 1] for the surface color. Default is 1.0 (opaque).

        hemi : str, optional
            Hemisphere designation ('lh' or 'rh'). Auto-detected from filename
            if None. Default is None.

        Raises
        ------
        FileNotFoundError
            If surface file cannot be found.
        ValueError
            If surface file format is unsupported or corrupted.

        Notes
        -----
        - Automatically detects hemisphere from filename if not provided.
        - Converts color string to RGB array if provided as hex.
        - Adds alpha channel to color for RGBA representation.
        - Creates default parcellation data for visualization.
        - Uses nibabel to read FreeSurfer and GIFTI geometry files, and PyVista for
          VTK, PLY, OBJ and STL files.
        - The mesh is always stored as triangulated ``pv.PolyData``: unstructured
          grids are reduced to their surface and polygons are triangulated.
        - Handles both left ('lh') and right ('rh') hemisphere surfaces.
        - If color is not provided, defaults to light gray ('#f0f0f0').

        Examples
        --------
        >>> surface = Surface()
        >>> surface.load_from_file('lh.pial')
        >>> print(f"Loaded {surface.mesh.n_points} vertices")
        >>>
        >>> # Explicit hemisphere specification
        >>> surface.load_from_file('brain_surface.surf', hemi='rh')
        """

        # Check if the surface file exists
        if isinstance(surface_file, Path):
            surface_file = str(surface_file)

        if not os.path.isfile(surface_file):
            raise FileNotFoundError(f"Surface file not found: {surface_file}")

        # Store the surface file path
        self.surf = surface_file

        # Validate alpha value
        if isinstance(alpha, int):
            alpha = float(alpha)

        # If the alpha is not in the range [0, 1], raise an error
        if not (0 <= alpha <= 1):
            raise ValueError(f"Alpha value must be in the range [0, 1], got {alpha}")

        # Handle color input
        color = cltcol.harmonize_colors(color, output_format="rgb")

        # Load the surface geometry
        self.mesh, self.volume_info = self._read_mesh_file(self.surf)

        # Hemisphere detection from filename. An explicit hemisphere always wins.
        if hemi is not None:
            self.hemi = hemi
        else:
            self.hemi = cltfree.detect_hemi(self.surf)

            # Fallback hemisphere detection from the file name (BIDS organization)
            if self.hemi is None:
                self.hemi = cltfree.detect_hemi(os.path.basename(self.surf))

            if self.hemi is None:
                self.hemi = "lh"  # Default to left hemisphere

        # Create default parcellation data
        self._create_default_parcellation(
            color=color,
            alpha=alpha,
        )

    ##############################################################################################
    @staticmethod
    def _read_mesh_file(surface_file: str) -> tuple[pv.PolyData, dict | None]:
        """
        Read a surface file into a triangulated PyVista mesh.

        The reader is chosen from the file extension: GIFTI (``.gii``,
        ``.surf.gii``) is read with nibabel, the formats PyVista understands
        (``.vtk``, ``.vtp``, ``.ply``, ``.obj``, ``.stl``) with PyVista, and
        anything else is tried as a FreeSurfer geometry file first and then
        with PyVista.

        Parameters
        ----------
        surface_file : str
            Path to an existing surface file.

        Returns
        -------
        pv.PolyData
            Triangulated surface mesh.

        dict or None
            Volume geometry stored in a FreeSurfer surface file, or None.

        Raises
        ------
        ValueError
            If the file cannot be read or does not contain a surface.
        """

        name = surface_file.lower()

        if name.endswith(".gii"):
            try:
                gii = nib.load(surface_file)
                vertices = gii.agg_data("pointset")
                faces = gii.agg_data("triangle")
            except Exception as e:
                raise ValueError(
                    f"Failed to load GIFTI file {surface_file}: {e}"
                ) from e

            # nibabel returns an empty tuple when the intent is not in the file
            if isinstance(vertices, tuple) or isinstance(faces, tuple):
                raise ValueError(
                    f"GIFTI file {surface_file} does not contain both a pointset "
                    "and a triangle array, so it is not a surface geometry file"
                )

            faces = np.asarray(faces)
            return (
                pv.PolyData(
                    np.asarray(vertices, dtype=np.float32),
                    np.c_[np.full(len(faces), 3), faces],
                ),
                None,
            )

        if name.endswith(tuple(Surface.PYVISTA_EXTENSIONS)):
            try:
                mesh = pv.read(surface_file)
            except Exception as e:
                raise ValueError(
                    f"Failed to load surface file {surface_file} with PyVista: {e}"
                ) from e
        else:
            try:
                # Files without volume geometry make nibabel warn
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    vertices, faces, volume_info = nib.freesurfer.read_geometry(
                        surface_file, read_metadata=True
                    )
                return (
                    pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces]),
                    dict(volume_info) or None,
                )
            except Exception as e:
                try:
                    mesh = pv.read(surface_file)
                except Exception as e2:
                    raise ValueError(
                        f"Failed to load surface file {surface_file} with error: {e}\n"
                        f"Also failed with PyVista: {e2}"
                    ) from e2

        # Legacy VTK files are often unstructured grids; keep only their surface
        if not isinstance(mesh, pv.PolyData):
            mesh = mesh.extract_surface()

        if mesh.n_points == 0 or mesh.n_cells == 0:
            raise ValueError(f"Surface file {surface_file} does not contain a surface")

        if not mesh.is_all_triangles:
            mesh = mesh.triangulate()

        return mesh, None

    ##############################################################################################
    def load_from_arrays(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: str | np.ndarray = "#f0f0f0",
        alpha: float = 1.0,
        hemi: str = None,
        surface_file: str = None,
    ) -> None:
        """
        Load surface geometry from vertex and face arrays.

        Parameters
        ----------
        vertices : np.ndarray
            Vertex coordinates with shape (n_vertices, 3).

        faces : np.ndarray
            Face connectivity with shape (n_faces, 3).

        color : str or np.ndarray, optional
            Color for the surface mesh. Can be a hex color string (e.g., '#f0f0f0')
            or an RGB array in [0, 1] or [0, 255] range. Default is '#f0f0f0'.

        alpha : float, optional
            Alpha transparency value in [0, 1] for the surface color. Default is 1.0 (opaque).

        hemi : str, optional
            Hemisphere designation ('lh' or 'rh'). Defaults to 'lh'.

        surface_file : str, optional
            Associated surface file path for metadata. Default is None.

        Raises
        ------
        ValueError
            If vertices or faces arrays have incorrect shapes.

        Examples
        --------
        >>> # Basic triangle mesh
        >>> vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        >>> faces = np.array([[0, 1, 2]])
        >>> surface = Surface()
        >>> surface.load_from_arrays(vertices, faces, hemi='lh')
        """

        # Validate alpha value
        if isinstance(alpha, int):
            alpha = float(alpha)

        # If the alpha is not in the range [0, 1], raise an error
        if not (0 <= alpha <= 1):
            raise ValueError(f"Alpha value must be in the range [0, 1], got {alpha}")

        # Handle color input
        color = cltcol.harmonize_colors(color, output_format="rgb")

        self.surf = surface_file
        self.mesh = self.create_mesh_from_arrays(vertices, faces)
        self.hemi = hemi if hemi is not None else "lh"  # Default to left hemisphere

        # Create default parcellation data
        self._create_default_parcellation(
            color=color,
            alpha=alpha,
        )

    ##############################################################################################
    def load_from_mesh(
        self,
        mesh: pv.PolyData,
        color: str | np.ndarray = "#f0f0f0",
        alpha: float = 1.0,
        hemi: str = None,
    ) -> None:
        """
        Load surface geometry from existing PyVista mesh object.

        Parameters
        ----------
        mesh : pv.PolyData
            PyVista mesh object containing surface geometry.

        color : str or np.ndarray, optional
            Color for the surface mesh. Can be a hex color string (e.g., '#f0f0f0')
            or an RGB array in [0, 1] or [0, 255] range. Default is '#f0f0f0'.

        alpha : float, optional
            Alpha transparency value in [0, 1] for the surface color. Default is 1.0 (opaque).

        hemi : str, optional
            Hemisphere designation ('lh' or 'rh'). Defaults to 'lh'.

        Notes
        -----
        Creates a deep copy of the input mesh to avoid modifying the original.
        Adds default surface colors if not present in the mesh.

        Examples
        --------
        >>> # From existing PyVista mesh
        >>> existing_mesh = pv.PolyData(vertices, faces)
        >>> surface = Surface()
        >>> surface.load_from_mesh(existing_mesh, hemi='rh')
        >>>
        >>> # From procedural mesh
        >>> sphere = pv.Sphere(radius=50)
        >>> surface.load_from_mesh(sphere, hemi='lh')
        """

        self.surf = None
        self.mesh = copy.deepcopy(mesh)  # Make a copy to avoid modifying the original
        self.hemi = hemi if hemi is not None else "lh"  # Default to left hemisphere

        # Validate alpha value
        if isinstance(alpha, int):
            alpha = float(alpha)

        # If the alpha is not in the range [0, 1], raise an error
        if not (0 <= alpha <= 1):
            raise ValueError(f"Alpha value must be in the range [0, 1], got {alpha}")

        # Handle color input
        color = cltcol.harmonize_colors(color, output_format="rgb")

        # Ensure mesh has default surface colors if not present
        self._create_default_parcellation(color=color, alpha=alpha)

    ##############################################################################################
    @classmethod
    def simulate_surface(
        cls,
        shape: str | pv.DataSet = "sphere",
        subdivide: int = 0,
        maps: str | list[str] | None = ("thickness", "curv", "sulc"),
        hemi: str = "lh",
        color: str | np.ndarray = "#f0f0f0",
        alpha: float = 1.0,
        name: str = None,
        seed: int = None,
        **shape_kwargs,
    ) -> "Surface":
        """
        Create a simulated Surface from a PyVista primitive and simulated maps.

        Builds the geometry with one of the PyVista mesh generators (sphere, cube,
        arrow, torus, ...), converts it to a purely triangular mesh and, optionally,
        adds simulated vertex-wise maps generated by :meth:`simulate_map`. The
        result is a regular :class:`Surface` object, so every method of the class
        (plotting, overlay handling, annotation loading, export, merging, ...) works
        on it.

        Parameters
        ----------
        shape : str or pv.DataSet, default 'sphere'
            Geometry to simulate. Either the name of one of the PyVista generators
            listed in :attr:`SIMULATED_SHAPES` ('sphere', 'icosphere', 'cube',
            'arrow', 'cone', 'cylinder', 'disc', 'plane', 'torus', 'ellipsoid',
            'capsule', 'pyramid', 'tetrahedron', 'octahedron', 'icosahedron' or
            'dodecahedron') or an already built PyVista mesh, whose outer surface is
            extracted and triangulated.

        subdivide : int, default 0
            Number of Loop subdivision passes applied to the triangulated mesh. Each
            pass splits every triangle into four, which is useful to obtain a
            denser mesh from the coarse primitives (a cube only has 8 vertices).

        maps : str, list of str or None, default ('thickness', 'curv', 'sulc')
            Names of the vertex-wise maps to simulate on the new surface. Each name
            is passed to :meth:`simulate_map`, which infers the type of measurement
            from the name. Use None or an empty list to create a surface without
            simulated overlays.

        hemi : {'lh', 'rh'}, default 'lh'
            Hemisphere designation stored in the resulting Surface.

        color : str or np.ndarray, optional
            Base color for the surface mesh, as accepted by :meth:`__init__`.
            Default is '#f0f0f0'.

        alpha : float, default 1.0
            Alpha transparency value in [0, 1] for the surface color.

        name : str, optional
            Name of the surface. Defaults to ``'simulated_<shape>'``.

        seed : int, optional
            Seed for the random number generator. Passing a seed makes every
            simulated map reproducible.

        **shape_kwargs : dict, optional
            Extra keyword arguments forwarded to the PyVista generator, for example
            ``radius=50``, ``theta_resolution=60`` for a sphere or
            ``nsub=5`` for an icosphere. Ignored when ``shape`` is a mesh.

        Returns
        -------
        Surface
            New Surface instance holding the simulated triangular mesh and the
            requested simulated maps.

        Raises
        ------
        ValueError
            If ``shape`` is not a known name or a PyVista mesh, if ``subdivide`` is
            negative, or if the generated mesh has no triangular faces.

        See Also
        --------
        simulate_map : Simulate a single vertex-wise map on an existing surface.
        SIMULATED_SHAPES : Mapping of shape names to PyVista generators.

        Notes
        -----
        The mesh is always passed through ``triangulate()`` and ``clean()``, so the
        resulting surface is guaranteed to use triangular faces only, as expected by
        :meth:`get_faces`, :meth:`get_edges` and the FreeSurfer export methods.

        Simulated surfaces and maps are meant for testing, benchmarking,
        documentation and demonstrations. They carry no biological information and
        must never be used as real data.

        Examples
        --------
        >>> # Default: a triangulated sphere with thickness, curvature and sulc
        >>> surf = Surface.simulate_surface(seed=42)
        >>> surf.get_faces().shape[1]
        3
        >>> sorted(surf.list_overlays())
        ['curv', 'default', 'sulc', 'thickness']
        >>>
        >>> # Other primitives, with arguments forwarded to PyVista
        >>> cube = Surface.simulate_surface('cube', subdivide=4, seed=0)
        >>> torus = Surface.simulate_surface('torus', maps=['thickness'], seed=0)
        >>> big = Surface.simulate_surface('icosphere', radius=70.0, nsub=5, seed=0)
        >>>
        >>> # A bare mesh, without any simulated map
        >>> arrow = Surface.simulate_surface('arrow', maps=None)
        >>>
        >>> # From an existing PyVista mesh
        >>> import pyvista as pv
        >>> custom = Surface.simulate_surface(pv.Superquadric(), seed=1)
        >>>
        >>> # Visualize the result
        >>> surf.plot(maps='thickness', cmap='inferno')  # doctest: +SKIP
        """

        if subdivide is None:
            subdivide = 0

        subdivide = int(subdivide)
        if subdivide < 0:
            raise ValueError(f"subdivide must be non-negative, got {subdivide}")

        # ------------------------------------------------------------------ #
        # Build the geometry with PyVista
        # ------------------------------------------------------------------ #
        if isinstance(shape, pv.DataSet):
            mesh = shape.copy()
            shape_label = "mesh"

        elif isinstance(shape, str):
            shape_label = shape.strip().lower()

            if shape_label not in cls.SIMULATED_SHAPES:
                raise ValueError(
                    f"Unknown shape '{shape}'. Available shapes: "
                    f"{sorted(cls.SIMULATED_SHAPES)}"
                )

            mesh = cls.SIMULATED_SHAPES[shape_label](**shape_kwargs)

        else:
            raise ValueError(
                "shape must be the name of a PyVista generator or a PyVista mesh, "
                f"got {type(shape).__name__}"
            )

        # A few generators (pv.Pyramid, for instance) return volumetric meshes,
        # so the outer surface is extracted before triangulating
        if not isinstance(mesh, pv.PolyData):
            try:
                mesh = mesh.extract_surface(algorithm="dataset_surface")
            except TypeError:
                # Older PyVista versions do not expose the 'algorithm' keyword
                mesh = mesh.extract_surface()

        # Some PyVista generators return strips, quads or polygons, so the mesh is
        # always triangulated. clean() removes the duplicated and unused points
        # that the generators can leave behind.
        mesh = mesh.triangulate().clean()

        if subdivide > 0:
            mesh = mesh.subdivide(subdivide, subfilter="loop")

        if mesh.n_cells == 0:
            raise ValueError(f"The generated '{shape_label}' mesh has no faces")

        vertices = np.asarray(mesh.points, dtype=np.float64).copy()
        faces = mesh.faces.reshape(-1, 4)[:, 1:4].astype(np.int64).copy()

        # ------------------------------------------------------------------ #
        # Assemble the Surface and simulate the requested maps
        # ------------------------------------------------------------------ #
        if name is None:
            name = f"simulated_{shape_label}"

        surface = cls(
            vertices=vertices,
            faces=faces,
            color=color,
            alpha=alpha,
            hemi=hemi,
            name=name,
        )

        if maps is not None:
            if isinstance(maps, str):
                maps = [maps]

            rng = np.random.default_rng(seed)

            for map_name in maps:
                # Draw an independent seed per map so the overlays differ from each
                # other while the surface as a whole stays reproducible
                surface.simulate_map(
                    map_name=map_name, seed=int(rng.integers(0, 2**32 - 1))
                )

        return surface

    ##############################################################################################
    def is_loaded(self) -> bool:
        """
        Check whether surface data has been loaded.

        Returns
        -------
        bool
            True if surface data is loaded, False otherwise.

        Examples
        --------
        >>> surface = Surface()
        >>> print(surface.is_loaded())  # False
        >>> surface.load_from_file('lh.pial')
        >>> print(surface.is_loaded())  # True
        """
        return self.mesh is not None

    ##############################################################################################
    def get_info(self, verbose: bool = True) -> dict:
        """
        Display and return comprehensive information about the Surface object.

        Provides a formatted overview of the surface including its identification,
        the geometry of the mesh, the global color and opacity used when no overlay
        is selected, and the vertex-wise maps currently loaded, indicating which of
        them are linked to a colortable.

        The method displays:
            - Basic identification (name, hemisphere, file path)
            - Mesh geometry (number of vertices and faces)
            - Global appearance (color and opacity of the default colortable)
            - Vertex-wise maps (type, data type and colortable availability)

        Parameters
        ----------
        verbose : bool, optional
            If True, prints the information in a formatted table to stdout.
            If False, only returns the info dictionary without printing.
            Default is True.

        Returns
        -------
        info : dict
            Dictionary containing the following keys:

            - 'name' : str
                Name of the surface ('unknown' if it was not supplied).

            - 'hemi' : str or None
                Hemisphere designation ('lh', 'rh', 'unknown' or None).

            - 'surf_file' : str or None
                Path to the surface file, or None if it was not loaded from a file.

            - 'is_loaded' : bool
                Whether the mesh contains geometry.

            - 'n_vertices' : int or None
                Number of vertices of the mesh.

            - 'n_faces' : int or None
                Number of faces of the mesh.

            - 'global_color' : str or None
                Hexadecimal color of the surface, taken from the 'default'
                colortable. It is None when that colortable holds more than one
                color, meaning the default map is a parcellation and each region
                carries its own color.

            - 'global_opacity' : float or None
                Opacity stored in the 'default' colortable, or None when the
                regions do not share the same opacity.

            - 'opacity_range' : tuple or None
                (min_opacity, max_opacity) across the entries of the 'default'
                colortable.

            - 'n_default_colors' : int
                Number of entries of the 'default' colortable.

            - 'active_overlay' : str or None
                Name of the overlay currently set as active.

            - 'n_overlays' : int
                Number of vertex-wise maps stored in the mesh.

            - 'overlays' : list of dict
                One dictionary per vertex-wise map with the keys 'name', 'type'
                (as reported by :meth:`list_overlays`), 'dtype', 'shape',
                'has_colortable' and 'n_regions' (None when there is no
                colortable).

        Examples
        --------
        >>> surf = Surface('lh.pial', name='bert_lh_pial')
        >>> info = surf.get_info()
        >>> # Only the dictionary, without printing
        >>> info = surf.get_info(verbose=False)
        >>> print(info['n_vertices'], info['global_color'])
        """

        WIDTH = 64  # inner content width (between the ║ borders)

        def _row(content: str) -> None:
            """Print a single bordered row, left-justified."""
            if len(content) > WIDTH:
                content = content[: WIDTH - 3] + "..."
            print(f"║{content.ljust(WIDTH)}║")

        def _trunc(s: str, max_w: int) -> str:
            """Truncate a string to fit within a column width."""
            return s if len(s) <= max_w else "..." + s[-(max_w - 3) :]

        # ── Gather information ────────────────────────────────────────────────────

        loaded = self.is_loaded()

        info: dict = {
            "name": getattr(self, "name", None),
            "hemi": getattr(self, "hemi", None),
            "surf_file": getattr(self, "surf", None),
            "is_loaded": loaded,
            "n_vertices": int(self.mesh.n_points) if loaded else None,
            "n_faces": int(self.mesh.n_cells) if loaded else None,
            "global_color": None,
            "global_opacity": None,
            "opacity_range": None,
            "n_default_colors": 0,
            "active_overlay": getattr(self, "active_scalar", None),
            "n_overlays": 0,
            "overlays": [],
        }

        # Global color and opacity are stored in the 'default' colortable
        default_ctable = self.colortables.get("default", {}).get("color_table", None)
        if default_ctable is not None and len(default_ctable) > 0:
            info["n_default_colors"] = len(default_ctable)

            # A single color is a global color. If the default map is a
            # parcellation there is one color per region and none of them is global.
            if len(default_ctable) == 1:
                rgb = np.asarray(default_ctable[0, :3], dtype=float)

                try:
                    info["global_color"] = cltcol.harmonize_colors(
                        rgb, output_format="hex"
                    )[0]
                except Exception:
                    info["global_color"] = None

            # Opacities can be stored either in [0, 1] or in [0, 255]
            opacities = np.asarray(default_ctable[:, 3], dtype=float)
            if opacities.size and opacities.max() > 1:
                opacities = opacities / 255

            info["opacity_range"] = (float(opacities.min()), float(opacities.max()))

            if np.allclose(opacities, opacities[0]):
                info["global_opacity"] = float(opacities[0])

        # Vertex-wise maps
        if loaded:
            overlay_types = self.list_overlays()

            for map_name in self.mesh.point_data.keys():
                map_data = self.mesh.point_data[map_name]
                ctable_info = self.colortables.get(map_name, None)

                info["overlays"].append(
                    {
                        "name": map_name,
                        "type": overlay_types.get(map_name, "unknown"),
                        "dtype": str(map_data.dtype),
                        "shape": tuple(map_data.shape),
                        "has_colortable": ctable_info is not None,
                        "n_regions": (
                            len(ctable_info["names"])
                            if ctable_info is not None
                            else None
                        ),
                    }
                )

            info["n_overlays"] = len(info["overlays"])

        # ── Print ─────────────────────────────────────────────────────────────────
        if verbose:

            print("╔" + "═" * WIDTH + "╗")
            _row("  SURFACE INFO".center(WIDTH))
            print("╠" + "═" * WIDTH + "╣")

            # — Identification ————————————————————————————————————————————————
            _row(f"  Name   : {_trunc(str(info['name'] or 'unknown'), WIDTH - 12)}")
            _row(f"  Hemi   : {info['hemi'] or 'N/A'}")
            _row(f"  File   : {_trunc(str(info['surf_file'] or 'N/A'), WIDTH - 12)}")

            # — Geometry ——————————————————————————————————————————————————————
            print("╠" + "═" * WIDTH + "╣")
            _row("  MESH GEOMETRY")

            if loaded:
                _row(f"    Vertices    : {info['n_vertices']:>20,}")
                _row(f"    Faces       : {info['n_faces']:>20,}")
            else:
                _row("    Vertices    :          N/A (not loaded)")
                _row("    Faces       :          N/A (not loaded)")

            # — Global appearance ——————————————————————————————————————————————
            print("╠" + "═" * WIDTH + "╣")
            _row("  GLOBAL APPEARANCE")

            if info["global_color"] is not None:
                _row(f"    Color       : {info['global_color']:>20}")

            elif info["n_default_colors"] > 1:
                # The default map is a parcellation: report its colortable instead
                colors_str = f"{info['n_default_colors']:,} region colors"
                _row(f"    Color       : {colors_str:>20}")
            else:
                _row("    Color       :          N/A")

            if info["global_opacity"] is not None:
                _row(f"    Opacity     : {info['global_opacity']:>20.2f}")

            elif info["opacity_range"] is not None:
                op_str = (
                    f"{info['opacity_range'][0]:.2f}  →  {info['opacity_range'][1]:.2f}"
                )
                _row(f"    Opacity     : {op_str:>20}")
            else:
                _row("    Opacity     :          N/A")

            # — Vertex-wise maps ———————————————————————————————————————————————
            print("╠" + "═" * WIDTH + "╣")
            _row("  VERTEX-WISE MAPS")
            _row(f"    Maps        : {info['n_overlays']:>20,}")
            _row(
                f"    Active map  : {_trunc(str(info['active_overlay'] or 'N/A'), 20):>20}"
            )

            for overlay in info["overlays"]:
                marker = "*" if overlay["name"] == info["active_overlay"] else " "
                _row(f"   {marker} {_trunc(overlay['name'], 24):<24} {overlay['type']}")

                if overlay["has_colortable"]:
                    _row(
                        f"       ↳ colortable : {overlay['n_regions']:,} region(s)"
                        f", dtype: {overlay['dtype']}"
                    )
                else:
                    _row(f"       ↳ no colortable, dtype: {overlay['dtype']}")

            print("╚" + "═" * WIDTH + "╝")

        return info

    ##############################################################################################
    def _create_default_parcellation(
        self, color: str | np.ndarray = "#f0f0f0", alpha: np.ndarray = 1.0
    ) -> None:
        """
        Create default parcellation data for surface visualization.

        Internal method that sets up basic parcellation with uniform surface
        colors for initial visualization before loading specific annotations.

        Parameters
        ----------

        color : str or np.ndarray
            Color for the surface mesh. Can be a hex color string (e.g., '#f0f0f0')
            or an RGB array in [0, 1] or [0, 255] range.

        alpha : float
            Alpha transparency value in [0, 1] for the surface color. Default is 1.0 (opaque).

        Notes
        -----
        Creates a single-region parcellation with default gray color values
        assigned to all vertices.
        """

        tmp_ctable = cltcol.colors_to_table(colors=color, alpha_values=alpha)
        tmp_ctable[:, :3] = tmp_ctable[:, :3] / 255  # Ensure colors are between 0 and 1

        self._store_parcellation_data(
            np.ones((self.mesh.n_points,), dtype=np.uint32) * int(tmp_ctable[0, 4]),
            tmp_ctable,
            ["default"],
            "default",
        )

    ##############################################################################################
    def create_mesh_from_arrays(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> pv.PolyData:
        """
        Create PyVista mesh object from vertex and face arrays.

        Parameters
        ----------
        vertices : np.ndarray
            Vertex coordinates with shape (n_vertices, 3).

        faces : np.ndarray
            Face connectivity with shape (n_faces, 3).

        Returns
        -------
        pv.PolyData
            PyVista mesh object with vertices, faces, and default surface colors.

        Raises
        ------
        ValueError
            If arrays have incorrect shapes or face indices are invalid.

        Notes
        -----
        Validates input arrays and creates properly formatted PyVista mesh
        with default surface colors. Adds normals to point data if provided.

        Examples
        --------
        >>> surface = Surface()
        >>> vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        >>> faces = np.array([[0, 1, 2]])
        >>> mesh = surface.create_mesh_from_arrays(vertices, faces)
        >>> print(f"Created mesh with {mesh.n_points} vertices")
        """

        # Validate array shapes
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("Vertices array must have shape (n_vertices, 3)")

        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Faces array must have shape (n_faces, 3)")

        # Check that face indices are valid
        if np.any(faces >= len(vertices)) or np.any(faces < 0):
            raise ValueError(
                "Face indices must be valid indices into the vertices array"
            )

        mesh = self._create_pyvista_mesh(vertices, faces)

        return mesh

    ##############################################################################################
    def _create_pyvista_mesh(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> pv.PolyData:
        """
        Internal method to create PyVista mesh from vertices and faces.

        Parameters
        ----------
        vertices : np.ndarray
            Vertex coordinates with shape (n_vertices, 3).

        faces : np.ndarray
            Face connectivity with shape (n_faces, 3).

        Returns
        -------
        pv.PolyData
            PyVista mesh object with default surface colors.

        Notes
        -----
        Handles PyVista-specific formatting requirements including adding
        the face size prefix and setting up default point data.
        """

        # Add column with 3's to faces array for PyVista
        faces_pv = np.c_[np.full(len(faces), 3), faces]

        mesh = pv.PolyData(vertices, faces_pv)
        vertices_colors = (
            np.ones((len(vertices), 3), dtype=np.uint8) * 240
        )  # Default colors
        mesh.point_data["default"] = np.c_[
            vertices_colors, np.ones(len(vertices), dtype=np.uint8) * 255
        ]
        return mesh

    ##############################################################################################
    def get_vertices(self) -> np.ndarray:
        """
        Get vertex coordinates from the surface mesh.

        Returns
        -------
        np.ndarray
            Array of vertex coordinates with shape (n_vertices, 3).

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> vertices = surface.get_vertices()
        >>> print(f"Surface has {len(vertices)} vertices")
        >>> print(f"First vertex: {vertices[0]}")
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")
        return self.mesh.points

    ##############################################################################################
    def get_faces(self) -> np.ndarray:
        """
        Get face connectivity from the surface mesh.

        Returns
        -------
        np.ndarray
            Array of face indices with shape (n_faces, 3). Each row contains
            three vertex indices forming a triangular face.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        Notes
        -----
        Extracts face connectivity from PyVista's internal format which stores
        faces as [n_vertices, vertex_id1, vertex_id2, ...]. This method returns
        only the vertex indices in standard format.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> faces = surface.get_faces()
        >>> print(f"Surface has {len(faces)} triangular faces")
        >>> print(f"First face connects vertices: {faces[0]}")
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        # PyVista stores faces as [n_vertices, vertex_id1, vertex_id2, ...]
        # We need to extract just the vertices indices
        faces_raw = self.mesh.faces
        n_faces = self.mesh.n_cells
        faces = faces_raw.reshape(n_faces, 4)[
            :, 1:4
        ]  # Skip the first column (n_vertices)
        return faces

    ###############################################################################################
    def get_edges(self, return_counts: bool = False) -> np.ndarray:
        """
        Extract unique edges from a triangular mesh using vectorized operations.

        This function efficiently extracts all unique edges from a triangular mesh
        represented as a faces array. Each triangle contributes three edges, and
        the function automatically removes duplicates that occur when triangles
        share edges.

        Parameters
        ----------
        return_counts : bool, optional
            If True, also return the count of how many faces each edge belongs to.
            This is useful for identifying boundary edges (count=1) vs interior
            edges (count=2). Default is False.

        Returns
        -------
        edges : np.ndarray of shape (n_edges, 2)
            Array of unique edges where each row contains two vertex indices
            [v1, v2] with v1 <= v2. Edges are sorted lexicographically.

        counts : np.ndarray of shape (n_edges,), optional
            Number of faces that contain each edge. Only returned if
            return_counts=True. Boundary edges have count=1, interior edges
            have count=2.

        Raises
        ------
        ValueError
            If faces array does not have exactly 3 columns (not triangular).
            If faces array is empty.
            If faces array contains negative indices.

        Examples
        --------
        >>> # Simple triangular mesh with 2 triangles sharing an edge
        >>> faces = np.array([[0, 1, 2], [1, 3, 2]])
        >>> edges = get_edges(faces)
        >>> print(edges)
        [[0 1]
        [0 2]
        [1 2]
        [1 3]
        [2 3]]

        >>> # Get edge counts to identify boundary vs interior edges
        >>> edges, counts = get_edges(faces, return_counts=True)
        >>> boundary_edges = edges[counts == 1]
        >>> interior_edges = edges[counts == 2]
        >>> print("Boundary edges:", boundary_edges)
        >>> print("Interior edges:", interior_edges)
        Boundary edges: [[0 1]
                        [0 2]
                        [1 3]
                        [2 3]]
        Interior edges: [[1 2]]

        >>> # Cube mesh (8 vertices, 12 triangular faces)
        >>> cube_faces = np.array([
        ...     [0, 1, 2], [0, 2, 3],  # Bottom face
        ...     [4, 5, 6], [4, 6, 7],  # Top face
        ...     [0, 1, 5], [0, 5, 4],  # Front face
        ...     [2, 3, 7], [2, 7, 6],  # Back face
        ...     [0, 3, 7], [0, 7, 4],  # Left face
        ...     [1, 2, 6], [1, 6, 5]   # Right face
        ... ])
        >>> edges = get_edges(cube_faces)
        >>> print(f"Cube has {len(edges)} unique edges")
        Cube has 18 unique edges

        Notes
        -----
        This function uses vectorized NumPy operations for high performance on
        large meshes. The algorithm:

        1. Extracts all three edges from each triangle simultaneously
        2. Sorts vertex pairs to canonical form (smaller index first)
        3. Uses numpy.unique to efficiently remove duplicates

        Time complexity: O(n log n) where n is the number of faces
        Space complexity: O(n) for intermediate arrays

        The canonical edge representation ensures that edge (i, j) and edge (j, i)
        are treated as the same edge, with the final representation always having
        the smaller vertex index first.

        See Also
        --------
        get_boundary_edges : Edges belonging to a single face.
        get_manifold_edges : Edges shared by exactly two faces.
        """

        # Getting the faces array from the mesh
        faces = (
            self.get_faces()
        )  # Extract only the vertex indices, skip the first column

        # Input validation
        if faces.size == 0:
            raise ValueError("Faces array cannot be empty")

        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(
                f"Faces array must have shape (n_faces, 3), got {faces.shape}"
            )

        if np.any(faces < 0):
            raise ValueError("Faces array cannot contain negative vertex indices")

        # Extract all edges from all triangles using vectorized operations
        # Each triangle contributes 3 edges: (v0,v1), (v1,v2), (v2,v0)
        all_edges = np.concatenate(
            [
                faces[:, [0, 1]],  # Edge from vertex 0 to vertex 1
                faces[:, [1, 2]],  # Edge from vertex 1 to vertex 2
                faces[:, [2, 0]],  # Edge from vertex 2 to vertex 0
            ],
            axis=0,
        )

        # Sort each edge to canonical form (smaller vertex index first)
        # This ensures (i,j) and (j,i) are treated as the same edge
        canonical_edges = np.sort(all_edges, axis=1)

        # Remove duplicate edges and optionally count occurrences
        if return_counts:
            unique_edges, counts = np.unique(
                canonical_edges, axis=0, return_counts=True
            )
            return unique_edges, counts
        else:
            unique_edges = np.unique(canonical_edges, axis=0)
            return unique_edges

    ###############################################################################################
    def get_map(self, map_name: str, copy: bool = True) -> np.ndarray:
        """
        Get the vertex-wise values of a map stored in the surface mesh.

        Parameters
        ----------
        map_name : str
            Name of the map (point data array) to get, e.g. 'thickness' or a
            parcellation name. Use ``list_overlays()`` to see the names.

        copy : bool, optional
            If True (default), return an independent copy, so changing it does
            not change the surface. If False, return the array the mesh stores:
            changing it changes the map on the surface.

        Returns
        -------
        np.ndarray
            Map values with shape (n_vertices,) for scalar maps or
            (n_vertices, n_components) for multi-component maps (e.g. colors
            or normals).

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        ValueError
            If the map does not exist in the mesh.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> surface.load_scalar_maps('lh.thickness', 'thickness')
        >>> thickness = surface.get_map('thickness')
        >>> print(f"Mean thickness: {thickness.mean():.2f} mm")

        See Also
        --------
        list_overlays : Names and types of the maps stored in the surface.
        get_overlay_info : Shape, data type and colortable of a map.
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        if map_name not in self.mesh.point_data:
            available = ", ".join(self.mesh.point_data.keys()) or "none"
            raise ValueError(
                f"Map '{map_name}' not found in the mesh. Available maps: {available}"
            )

        # PyVista returns a view of the VTK array: copy it unless asked not to
        map_data = self.mesh.point_data[map_name]
        return np.array(map_data, copy=True) if copy else map_data

    ###############################################################################################
    def get_boundary_edges(self) -> np.ndarray:
        """
        Extract only the boundary edges from a triangular mesh.

        Boundary edges are those that belong to only one triangle, indicating
        the mesh boundary or holes in the mesh.

        Parameters
        ----------
        faces : np.ndarray of shape (n_faces, 3)
            Triangular mesh faces array.

        Returns
        -------
        boundary_edges : np.ndarray of shape (n_boundary_edges, 2)
            Array of boundary edges where each edge belongs to only one face.

        Examples
        --------
        >>> # Mesh with a hole (incomplete sphere)
        >>> faces = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2]])
        >>> boundary = get_boundary_edges(faces)
        >>> print("Boundary edges:", boundary)
        """

        edges, counts = self.get_edges(return_counts=True)
        return edges[counts == 1]

    ###############################################################################################
    def get_manifold_edges(self) -> np.ndarray:
        """
        Extract only the manifold (interior) edges from a triangular mesh.

        Manifold edges are those shared by exactly two triangles, indicating
        proper mesh topology without boundaries or non-manifold geometry.

        Parameters
        ----------
        faces : np.ndarray of shape (n_faces, 3)
            Triangular mesh faces array.

        Returns
        -------
        manifold_edges : np.ndarray of shape (n_manifold_edges, 2)
            Array of manifold edges where each edge belongs to exactly two faces.

        Examples
        --------
        >>> # Closed mesh (tetrahedron)
        >>> faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]])
        >>> manifold = get_manifold_edges(faces)
        >>> print("Manifold edges:", manifold)
        """
        edges, counts = self.get_edges(return_counts=True)
        return edges[counts == 2]

    ###############################################################################################
    def get_edge_graph(self, weighted: bool = True) -> csr_matrix:
        """
        Graph of the mesh edges as a symmetric sparse matrix.

        Parameters
        ----------
        weighted : bool, default True
            If True, every edge is weighted by its length (in the units of the
            vertex coordinates, usually mm). Otherwise the graph is binary.

        Returns
        -------
        scipy.sparse.csr_matrix of shape (n_vertices, n_vertices)
            Entry (i, j) holds the weight of the edge between vertices i and j.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        Notes
        -----
        Zero-length edges (duplicated vertices) get a tiny positive weight
        (1e-12) so that they are not dropped from the sparse matrix, which would
        disconnect the graph for shortest-path algorithms.

        Vertices that belong to no face are kept as isolated nodes, so the
        matrix always has one row per vertex.

        See Also
        --------
        get_edges : The unique edges of the mesh.
        clabtoolkit.networktools.edges_to_csr : Edge list to sparse graph.

        Examples
        --------
        >>> from scipy.sparse.csgraph import dijkstra
        >>> surf = Surface.simulate_surface('sphere', maps=None)
        >>> graph = surf.get_edge_graph()
        >>> # Geodesic distance (along the edges) from vertex 0 to every vertex
        >>> dist = dijkstra(graph, directed=False, indices=0)
        """

        from . import networktools as cltnet

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        edges = self.get_edges()
        values = None
        if weighted:
            vertices = np.asarray(self.get_vertices(), dtype=np.float64)
            values = np.linalg.norm(
                vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1
            )
            values = np.maximum(values, 1e-12)

        return cltnet.edges_to_csr(edges, values, n_vertices=self.mesh.n_points)

    ##############################################################################################
    def get_enclosed_volume(self, signed: bool = False) -> float:
        """
        Volume enclosed by the surface mesh.

        Parameters
        ----------
        signed : bool, default False
            If True, return the signed volume, which is positive when the faces
            are oriented with their normals pointing outwards and negative when
            they point inwards. Otherwise return its absolute value.

        Returns
        -------
        float
            Enclosed volume, in the cubed units of the vertex coordinates.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        Notes
        -----
        Sum of the signed volumes of the tetrahedra formed by the origin and
        every face (divergence theorem). The result is only meaningful for a
        closed mesh.

        Examples
        --------
        >>> surf = Surface.simulate_surface('sphere', radius=10, maps=None)
        >>> surf.get_enclosed_volume()  # close to 4/3 * pi * 10**3
        >>> surf.get_enclosed_volume(signed=True) > 0  # Faces oriented outwards
        True
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        vertices = np.asarray(self.get_vertices(), dtype=np.float64)
        faces = self.get_faces()
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

        return volume if signed else abs(volume)

    ##############################################################################################
    def compute_normals(self, outward: bool = False) -> None:
        """
        Compute and store vertex normals for the surface mesh.

        Calculates unit normal vectors for each vertex and stores them in the
        mesh point data under the key "Normals". Normals are automatically
        normalized to unit length.

        Parameters
        ----------
        outward : bool, default False
            If True, the normals are flipped when the signed volume of the mesh
            is negative (faces oriented inwards), so that they point out of a
            closed surface whatever the face orientation of the file.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.
        RuntimeError
            If computed normals have zero length and cannot be normalized.

        Notes
        -----
        Uses PyVista's built-in normal computation which averages face normals
        at each vertex. The resulting normals are forced to be unit vectors.
        Vertices that belong to no face get a zero normal. Overwrites any
        existing normals in the mesh.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> surface.compute_normals()
        >>> normals = surface.get_normals()
        >>> print(f"Computed {len(normals)} unit normal vectors")
        >>>
        >>> # Check that normals are unit vectors
        >>> norms = np.linalg.norm(normals, axis=1)
        >>> print(f"Normal lengths range: {norms.min():.3f} - {norms.max():.3f}")
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        self.mesh.compute_normals(inplace=True)  # Compute normals and store in mesh

        # Force the normals to be unit vectors
        if "Normals" in self.mesh.point_data:
            normals = np.asarray(self.mesh.point_data["Normals"], dtype=np.float64)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            if not np.any(norms > 0):
                raise RuntimeError(
                    "Computed normals have zero length. Cannot normalize."
                )
            normals = np.divide(
                normals, norms, out=np.zeros_like(normals), where=norms > 0
            )
            if outward and self.get_enclosed_volume(signed=True) < 0:
                normals = -normals
            self.mesh.point_data["Normals"] = normals

    ##############################################################################################
    def get_normals(self) -> np.ndarray | None:
        """
        Get vertex normals from the surface mesh if available.

        Returns
        -------
        np.ndarray or None
            Array of normal vectors with shape (n_vertices, 3) if normals
            have been computed, None otherwise.

        Notes
        -----
        Returns None if normals haven't been computed yet. Use compute_normals()
        to calculate normals before calling this method.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> normals = surface.get_normals()
        >>> if normals is not None:
        ...     print(f"Found {len(normals)} normal vectors")
        ... else:
        ...     print("No normals computed yet")
        ...     surface.compute_normals()
        ...     normals = surface.get_normals()
        """

        if not self.is_loaded():
            return None

        return self.mesh.point_data.get("Normals", None)

    ##############################################################################################
    def load_annotation(
        self,
        annotation: str | Path | cltfree.AnnotParcellation,
        parc_name: str = None,
    ) -> None:
        """
        Load parcellation annotation onto surface for visualization.

        Loads FreeSurfer annotation files or AnnotParcellation objects,
        storing labels and color information for region-based visualization.

        Parameters
        ----------
        annotation : str , Path or AnnotParcellation
            Path to annotation file (.annot) or AnnotParcellation object.

        parc_name : str
            Name for parcellation reference in visualizations.

        Raises
        ------
        FileNotFoundError
            If annotation file cannot be found.

        ValueError
            If invalid input type or vertex count mismatch.

        Examples
        --------
        >>> # Load Desikan-Killiany parcellation
        >>> surface.load_annotation('lh.aparc.annot', 'aparc')
        >>>
        >>> # Load from object
        >>> annot = AnnotParcellation('lh.aparc.a2009s.annot')
        >>> surface.load_annotation(annot, 'destrieux')
        """

        if isinstance(annotation, Path):
            annotation = str(annotation)

        # Handle different input types
        if isinstance(annotation, str):
            # Input is a file path
            if not os.path.isfile(annotation):
                raise FileNotFoundError(f"Annotation file not found: {annotation}")

            # Create AnnotParcellation object to benefit from its processing and cleaning
            annot_parc = cltfree.AnnotParcellation()
            annot_parc.load_from_file(parc_file=annotation, annot_id=parc_name)

        elif (
            hasattr(annotation, "codes")
            and hasattr(annotation, "regtable")
            and hasattr(annotation, "regnames")
        ):
            # Input is an AnnotParcellation object
            annot_parc = copy.deepcopy(annotation)
            if parc_name is not None:
                annot_parc.id = parc_name

        else:
            raise ValueError(
                "annot_input must be either a file path (str) or an AnnotParcellation object"
            )

        # Extract the processed and cleaned data from AnnotParcellation
        labels = annot_parc.codes
        reg_ctable = annot_parc.regtable.astype(np.float32)  # Ensure colors are float32
        reg_names = annot_parc.regnames  # Already processed as strings

        # Validate that the number of vertices matches
        if len(labels) != self.mesh.n_points:
            raise ValueError(
                f"Number of vertices in annotation ({len(labels)}) does not match surface ({self.mesh.n_points})"
            )
        # If parc_name is not provided, use the annot_id from AnnotParcellation

        if parc_name is None:
            parc_name = annot_parc.id

        # Store the parcellation data
        reg_ctable[:, :3] = reg_ctable[:, :3] / 255  # Ensure colors are between 0 and 1

        # If all the opacity values are 0 set them to 1
        if np.all(reg_ctable[:, 3] == 0):
            reg_ctable[:, 3] = 1.0

        self._store_parcellation_data(labels, reg_ctable, reg_names, parc_name)

        # Store reference to AnnotParcellation object for advanced operations
        self.colortables[parc_name]["annot_object"] = annot_parc

    ##############################################################################################
    def _store_parcellation_data(
        self,
        labels: np.ndarray,
        reg_ctable: np.ndarray,
        reg_names: list[str],
        parc_name: str,
    ) -> None:
        """
        Store parcellation data and create color mappings.

        Internal method for organizing parcellation labels, colors, and names
        in surface object for visualization and analysis.

        Parameters
        ----------
        labels : np.ndarray
            Label values for each vertex.

        reg_ctable : np.ndarray
            Color table with RGBA values for each region.

        reg_names : list
            Region names corresponding to color table.

        parc_name : str
            Name of the parcellation.

        Notes
        -----
        Stores labels in mesh point data and creates organized color table
        structure. Also calls color table creation for visualization.
        """

        # Store labels in mesh
        self.mesh.point_data[parc_name] = labels

        # Store parcellation information in organized structure
        self.colortables[parc_name] = {
            "names": reg_names,
            "color_table": reg_ctable,
            "lookup_table": None,  # Will be populated by _create_parcellation_colortable if needed
        }

    ##############################################################################################
    def _get_parcellation_data(
        self, annotation: str | Path | cltfree.AnnotParcellation
    ) -> cltfree.AnnotParcellation:
        """
        Load or retrieve parcellation data from annotation file or object.
        Handles both file paths and AnnotParcellation objects, ensuring
        consistent data retrieval for visualization and analysis.

        Parameters
        ----------
        annotation : str, Path or AnnotParcellation
            Path to annotation file (.annot) or AnnotParcellation object.

        Returns
        -------
        cltfree.AnnotParcellation
            AnnotParcellation object containing parcellation data.

        Raises
        ------
        FileNotFoundError
            If annotation file cannot be found and no colortable is available.

        ValueError
            If annotation input type is invalid or does not match expected formats.

        Notes
        -----
        - If annotation is a file path, it checks for existence and loads the data.

        - If annotation is an AnnotParcellation object, it returns a deep copy to avoid
        modifying the original object.

        - If the annotation file is not found, it attempts to load from colortables
        if available.
        - If no colortable is available, it raises a FileNotFoundError.

        Examples
        --------
        >>> # Load from annotation file
        >>> annot_parc = surface._get_parcellation_data('lh.aparc.annot')
        >>>
        """

        if isinstance(annotation, Path):
            annotation = str(annotation)

        # If map_name is not provided, use the first column name from the DataFrame
        if isinstance(annotation, str):
            # Check if the annotation file exists
            if not os.path.isfile(annotation) and annotation in self.mesh.point_data:
                # If the annotation file is not found, try to load it from the colortables

                # Extract the annotation data
                maps_array = self.mesh.point_data[annotation]

                # If there is a colortable for this map, use it
                if annotation in self.colortables:
                    ctable = self.colortables[annotation]["color_table"]
                    struct_names = self.colortables[annotation]["names"]

                    # Create AnnotParcellation object from the data
                    parc = cltfree.AnnotParcellation()
                    parc.create_from_data(maps_array, ctable, struct_names)
                else:
                    raise FileNotFoundError(
                        f"Annotation file not found: {annotation} and no colortable available"
                    )

            elif os.path.isfile(annotation):
                # Create AnnotParcellation object to benefit from its processing and cleaning
                parc = cltfree.AnnotParcellation()
                parc.load_from_file(parc_file=annotation)
            else:
                raise FileNotFoundError(f"Annotation file not found: {annotation}")

        elif isinstance(annotation, cltfree.AnnotParcellation):
            parc = copy.deepcopy(
                annotation
            )  # Use a copy to avoid modifying the original object

        return parc

    ##############################################################################################
    def load_scalar_maps(
        self,
        scalar_map: str | Path | np.ndarray | pd.DataFrame,
        annotation: str | Path | cltfree.AnnotParcellation = None,
        maps_names: str | list[str] = None,
    ) -> None:
        """
        Load data from a FreeSurfer vertex-wise map, a numpy array, a CSV file or
        pandas Dataframe onto surface for visualization.

        Handles both vertex-wise data (one value per vertex) and region-wise data
        (requires annotation for mapping to vertices). It is important that the CSV file
        has a header row with column names because the first row is used to name the maps.

        If it contains region-wise data then the Annotation file is mandatory.

        Parameters
        ----------
        scalar_map : str, Path, pd.DataFrame
            Path to a FreeSurfer vertex-wise map file, a CSV file, a numpy array or a
            pandas DataFrame.

        annotation : str, Path or AnnotParcellation, optional
            Annotation file/object for mapping region data to vertices.
            Required if the Dataframe has region-wise data. Default is None.

        maps_names : str or list, optional
            Names for scalar data. If None, uses column names from CSV.
            Default is None.

        Raises
        ------
        FileNotFoundError
            If map file or annotation file cannot be found.

        ValueError
            If annot_file required but not provided or invalid type.

        ValueError
            If maps_names length does not match number of columns in CSV.

        Notes
        -----
        Automatically detects if the array, the CSV or the array contains vertex-wise
        or region-wise data based on the number of rows. If the number of rows matches
        the number of vertices in the mesh, it is treated as vertex-wise data.
        Otherwise, it is treated as region-wise data and requires an annotation file to
        map region values to vertices.

        The annotation can be provided as a file path, a string or as an AnnotParcellation object.
        If the annotation file is not found, it will try to load it from the colortables
        associated with the surface.

        If maps_names is not provided, it uses the column names from the CSV file.
        If the annotation is provided as a string, it will try to load it as an AnnotParcellation
        object. If it is provided as an AnnotParcellation object, it will use it directly.


        Examples
        --------
        >>> surf_lh = cltsurf.Surface("/opt/freesurfer/subjects/fsaverage/surf/lh.pial")

        >>> # Example 1: Reading a region-wise map from a CSV file and selecting a specific column name
        >>> print("Example 1: Reading a region-wise map from a CSV file with a specific column name")
        >>> surf_lh.load_scalar_maps("/tmp/values.csv",
                                        annotation="/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot",
                                        maps_names="region_index")

        >>> print("Loaded maps from CSV file for an specific column name:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 2: Reading a region-wise map from a dataframe and selecting a column with specified name
        >>> import pandas as pd
        >>> values_df = pd.read_csv("/tmp/values.csv")
        >>> print("Example 2: Reading a region-wise map from a DataFrame with specified names")
        >>> surf_lh.load_scalar_maps(values_df,
                                        annotation="/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot",
                                        maps_names=["value"])

        >>> print(" Loaded maps from DataFrame with specified names:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 3: Reading a region-wise map from a numpy array without specifying names
        >>> import pandas as pd
        >>> print("Example 3: Reading a region-wise map from a numpy array without specifying names")
        >>> values_df = pd.read_csv("/tmp/values.csv")
        >>> surf_lh.load_scalar_maps(values_df.to_numpy(),
                                        annotation="/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot")

        >>> print("Loaded maps from numpy array without specifying names:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> ######### Creating a csv with values as the number of vertices
        >>> import pandas as pd
        >>> n_points = surf_lh.mesh.n_points
        >>> values_df = pd.DataFrame({'vertex_index': np.arange(n_points), 'vertex_value': np.random.rand(n_points)})

        >>> values_df.to_csv("/tmp/values-vertexwise.csv", index=False)

        >>> # Example 4: Loading vertex-wise maps from a CSV file
        >>> print("Example 4: Loading vertex-wise maps from a CSV file")
        >>> surf_lh.load_scalar_maps("/tmp/values-vertexwise.csv"
                                        )
        >>> print("Loaded vertex-wise maps from CSV file:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 5: Reading a region-wise map from a numpy array and an specified name
        >>> print("Example 5: Reading a region-wise map from a numpy array with specified names")
        >>> import numpy as np
        >>> values_array = np.random.rand(n_points)
        >>> surf_lh.load_scalar_maps(values_array,
                                        maps_names=["ex5_vertex_value_array"])
        >>> print("Loaded vertex-wise maps from numpy array:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 6: Creating a numpy array without specifying names
        >>> values_array = np.random.rand(n_points)
        >>> print("Example 6: Creating a numpy array with values as the number of vertices without specifying names")
        >>> surf_lh.load_scalar_maps(values_array)
        >>> print("Loaded vertex-wise maps from numpy array without specifying names:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 7: Reading a FreeSurfer map file
        >>> print("Example 7: Reading a FreeSurfer map file")
        >>> surf_lh.load_scalar_maps("/opt/freesurfer/subjects/fsaverage/surf/lh.thickness",
                                        maps_names=["cthickness"])
        >>> print("Loaded vertex-wise maps from FreeSurfer map file:")
        >>> print(surf_lh.list_overlays())
        >>> print("")

        >>> # Example 8: Reading multiple FreeSurfer map files
        >>> print("Example 8: Reading multiple FreeSurfer map files specifying names")
        >>> list_of_maps = [
            "/opt/freesurfer/subjects/fsaverage/surf/lh.thickness",
            "/opt/freesurfer/subjects/fsaverage/surf/lh.curv",
            "/opt/freesurfer/subjects/fsaverage/surf/lh.sulc"]

        >>> maps_names = ["thickness", "curvature", "sulc"]

        >>> for i, map_file in enumerate(list_of_maps):
            surf_lh.load_scalar_maps(map_file, maps_names=maps_names[i])
        >>> print("Loaded vertex-wise maps from FreeSurfer map files:")
        >>> print(surf_lh.list_overlays())
        >>> print("")
        """

        if maps_names is not None:
            if isinstance(maps_names, str):
                maps_names = [maps_names]

        if isinstance(scalar_map, pd.DataFrame):
            # If map_file is a DataFrame, use it directly
            maps_df = copy.deepcopy(scalar_map)

            # Filter the columns that that are equal to the maps_names if maps_names is provided
            if maps_names is not None:
                maps_df = maps_df[maps_names]

        elif isinstance(scalar_map, np.ndarray):

            if scalar_map.ndim == 1:
                # If it is a row vector convert it to a column vector
                # If scalar_map is a 1D numpy array, convert it to a 2D array
                scalar_map = scalar_map[:, np.newaxis]

            # If the maps names are not provided, create default names
            if maps_names is None:
                # Create default names for the maps
                tmp_names = [f"map_{i}" for i in range(scalar_map.shape[1])]
                maps_df = pd.DataFrame(scalar_map, columns=tmp_names)
            else:
                if len(maps_names) != scalar_map.shape[1]:
                    raise ValueError(
                        "Length of maps_names must match the number of columns in the numpy array"
                    )
                # If scalar_map is a numpy array, convert it to a DataFrame
                maps_df = pd.DataFrame(scalar_map, columns=maps_names)

        else:
            if isinstance(scalar_map, Path):
                scalar_map = str(scalar_map)

            if not os.path.isfile(scalar_map):
                raise FileNotFoundError(f"Map file not found: {scalar_map}")

            if scalar_map.lower().endswith(".gii"):
                self._load_gifti_map(scalar_map, maps_names)
                return

            if scalar_map.lower().endswith((".mgh", ".mgz")):
                self._load_mgh_map(scalar_map, maps_names)
                return

            # Read the map file into a DataFrame. Only a file that cannot be read
            # as a table is treated as a FreeSurfer morphometry file.
            try:
                maps_df = cltmisc.smart_read_table(scalar_map)
            except (ValueError, pd.errors.ParserError, UnicodeDecodeError):
                self._load_morph_file(scalar_map, maps_names)
                return
            if maps_names is not None:
                maps_df = maps_df[maps_names]

        if annotation is not None:
            if isinstance(annotation, Path):
                annotation = str(annotation)

            if not isinstance(annotation, (str, cltfree.AnnotParcellation)):
                raise ValueError(
                    "annotation must be a string or an AnnotParcellation object"
                )

        if maps_names is not None:
            if isinstance(maps_names, str):
                maps_names = [maps_names]

            elif not isinstance(maps_names, list):
                raise ValueError("maps_names must be a string or a list of strings")

            if len(maps_names) != maps_df.shape[1]:
                raise ValueError(
                    "Length of maps_names must match the number of columns in the DataFrame"
                )

        else:
            # If maps_names is not provided, use the column names from the DataFrame
            maps_names = maps_df.columns.tolist()

        # If the number of rows of the dataframe is equal to the number of vertices, we can use it directly
        if maps_df.shape[0] == self.mesh.n_points:
            vertex_maps = maps_df.to_numpy()
        else:
            if annotation is None:
                raise ValueError(
                    "annotation must be provided if map_file does not match the number of vertices"
                )
            # Extracting the parcellation data
            parc = self._get_parcellation_data(annotation)

            vertex_maps = parc.map_values(
                regional_values=maps_df, is_dataframe=True
            ).to_numpy()

        for i, map_name in enumerate(maps_names):
            # Ensure the map data is a 1D array
            map_data = vertex_maps[:, i]

            # Store the map data in the mesh point data
            self.mesh.point_data[map_name] = map_data

    ##############################################################################################
    def _load_gifti_map(self, map_file: str, maps_names: list[str] = None) -> None:
        """Load a GIFTI functional/shape file (e.g. thickness.shape.gii) as vertex-wise maps."""

        gii = nib.load(map_file)
        arrays = [np.squeeze(darray.data) for darray in gii.darrays]

        if len(arrays) == 0:
            raise ValueError(f"Map file {map_file} does not contain any data array")

        for array in arrays:
            if array.ndim != 1 or array.shape[0] != self.mesh.n_points:
                raise ValueError(
                    f"Map file {map_file} does not match the number of vertices"
                )

        if maps_names is None:
            # BIDS-like names end with the measure (..._thickness.shape.gii)
            stem = os.path.basename(map_file)
            for suffix in (".shape.gii", ".func.gii", ".gii"):
                if stem.lower().endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            stem = stem.split("_")[-1] or stem
            maps_names = (
                [stem]
                if len(arrays) == 1
                else [f"{stem}_{i}" for i in range(len(arrays))]
            )
        elif len(maps_names) != len(arrays):
            raise ValueError(
                "Length of maps_names must match the number of data arrays in the GIFTI file"
            )

        for map_name, array in zip(maps_names, arrays, strict=True):
            self.mesh.point_data[map_name] = array

    ##############################################################################################
    def _load_mgh_map(self, map_file: str, maps_names: list[str] = None) -> None:
        """Load a FreeSurfer MGH/MGZ surface map (one value per vertex, stored as a
        volume of shape (n_vertices, 1, 1), or (n_vertices, 1, 1, n_frames)) as
        vertex-wise maps."""

        data = np.asarray(nib.load(map_file).get_fdata(), dtype=np.float64)

        if (
            data.ndim < 3
            or data.shape[0] != self.mesh.n_points
            or (np.prod(data.shape[1:3]) != 1)
        ):
            raise ValueError(
                f"Map file {map_file} does not match the number of vertices"
            )

        frames = data.reshape(self.mesh.n_points, -1)

        if maps_names is None:
            # lh.thickness.mgz -> thickness, sub-01_hemi-L_thickness.mgh -> thickness
            stem = os.path.basename(map_file)
            for suffix in (".mgh", ".mgz"):
                if stem.lower().endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            if stem.split(".")[0] in ("lh", "rh") and "." in stem:
                stem = stem.split(".", 1)[1]
            stem = stem.split("_")[-1] or stem
            maps_names = (
                [stem]
                if frames.shape[1] == 1
                else [f"{stem}_{i}" for i in range(frames.shape[1])]
            )
        elif len(maps_names) != frames.shape[1]:
            raise ValueError(
                "Length of maps_names must match the number of frames in the MGH file"
            )

        for i, map_name in enumerate(maps_names):
            self.mesh.point_data[map_name] = frames[:, i]

    ##############################################################################################
    def _load_morph_file(self, map_file: str, maps_names: list[str] = None) -> None:
        """Load a FreeSurfer morphometry file (e.g. lh.thickness) as a vertex-wise map."""

        tmp_map = nib.freesurfer.read_morph_data(str(map_file))

        if tmp_map.shape[0] != self.mesh.n_points:
            raise ValueError(
                f"Map file {map_file} does not match the number of vertices"
            )

        if maps_names is None:
            # FreeSurfer files are named <hemi>.<measure>, so in that case the
            # measure is the meaningful part of the name.
            map_name, extension = os.path.splitext(os.path.basename(map_file))
            if map_name in ["lh", "rh"] and extension:
                map_name = extension.lstrip(".")
        else:
            if len(maps_names) != 1:
                raise ValueError(
                    "maps_names must be a single string or a list with one name"
                )
            map_name = maps_names[0]

        self.mesh.point_data[map_name] = tmp_map

    ##############################################################################################
    def export_map(
        self,
        overlay_name: str,
        filename: str | Path,
        overwrite: bool = False,
    ) -> str:
        """
        Export an overlay, as an annotation file or as a vertex-wise map.

        Chooses the output format from the nature of the overlay: overlays that
        have an associated colortable are parcellations and are written as
        FreeSurfer .annot files, keeping their region names and colors, while
        overlays without a colortable are continuous measurements and are written
        as vertex-wise maps.

        Parameters
        ----------
        overlay_name : str
            Name of the overlay to export, as listed by :meth:`list_overlays`.

        filename : str or Path
            Output file. For a parcellation, '.annot' is appended when it is
            missing. For a map, the extension selects the format and the name is
            used as given:

            - '.mgh' or '.mgz': FreeSurfer MGH volume of shape (n_vertices, 1, 1).
            - '.gii': GIFTI functional/shape file (e.g. ``lh.thickness.shape.gii``).
            - Any other extension, or none: FreeSurfer binary morphometry file
              (e.g. ``lh.thickness``).

        overwrite : bool, default False
            Whether to overwrite an existing file.

        Returns
        -------
        str
            Path of the file that was written. It differs from ``filename`` when
            '.annot' was appended to the name of a parcellation.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        ValueError
            If ``overlay_name`` or ``filename`` is invalid, if the overlay does not
            exist, if the overlay is not vertex-wise scalar data (colors or normals
            cannot be exported this way), or if the file exists and ``overwrite``
            is False.

        FileNotFoundError
            If the output directory does not exist.

        See Also
        --------
        export_annotation : Export a parcellation, without the format dispatch.
        list_overlays : List the overlays and their types.
        load_scalar_maps : Load vertex-wise maps back onto a surface.

        Notes
        -----
        The FreeSurfer binary morphometry format, the one used by files such as
        ``lh.thickness`` or ``lh.curv``, stores one float per vertex without any
        header naming the measurement, so the meaning is carried by the file name
        alone. Because it is the fallback, a map written to a name with an
        unrecognized extension (e.g. ``map.txt``) is also stored in this binary
        format.

        Maps are written as float32 in every format.

        Colortables are exported by :meth:`export_annotation`, which works on a
        copy, so the colortable of this surface is never modified.

        Examples
        --------
        >>> surf = Surface.simulate_surface('icosphere', nsub=5, seed=0)
        >>>
        >>> # No colortable: written as a FreeSurfer map
        >>> surf.export_map('thickness', '/tmp/lh.thickness')
        '/tmp/lh.thickness'
        >>>
        >>> # Same map in other formats
        >>> surf.export_map('thickness', '/tmp/lh.thickness.mgz')  # doctest: +SKIP
        >>> surf.export_map('thickness', '/tmp/lh.thickness.shape.gii')  # doctest: +SKIP
        >>>
        >>> # With a colortable: written as an annotation
        >>> from clabtoolkit.freesurfertools import AnnotParcellation
        >>> parc = AnnotParcellation.simulate_annotation(surf, n_regions=8, seed=0)
        >>> surf.load_annotation(parc, 'simulated')
        >>> surf.export_map('simulated', '/tmp/lh.simulated')
        '/tmp/lh.simulated.annot'
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        if not isinstance(overlay_name, str) or not overlay_name:
            raise ValueError("overlay_name must be a non-empty string")

        if overlay_name not in self.mesh.point_data:
            raise ValueError(
                f"Overlay '{overlay_name}' not found in mesh point data. "
                f"Available overlays: {sorted(self.mesh.point_data.keys())}"
            )

        if isinstance(filename, Path):
            filename = str(filename)

        if not isinstance(filename, str) or not filename:
            raise ValueError("filename must be a non-empty string or a Path")

        # ------------------------------------------------------------------ #
        # Parcellations keep their region names and colors, so they go out as
        # annotation files
        # ------------------------------------------------------------------ #
        if overlay_name in self.colortables:
            if not filename.endswith(".annot"):
                filename = f"{filename}.annot"

            self.export_annotation(
                filename=filename, parc_name=overlay_name, overwrite=overwrite
            )

            return filename

        # ------------------------------------------------------------------ #
        # Everything else is a vertex-wise map
        # ------------------------------------------------------------------ #
        overlay = np.asarray(self.mesh.point_data[overlay_name])

        if overlay.ndim != 1:
            raise ValueError(
                f"Overlay '{overlay_name}' has shape {overlay.shape} and is not "
                "vertex-wise scalar data. Colors and normals cannot be exported "
                "as a map or as an annotation"
            )

        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True "
                "or choose a different name."
            )

        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        values = np.ascontiguousarray(overlay, dtype=np.float32)

        map_format = os.path.basename(filename).split(".")[-1].lower()

        if map_format in ("mgh", "mgz"):
            # Surface maps are stored as a volume with a single row and slice
            nib.save(
                nib.MGHImage(values.reshape(-1, 1, 1), np.eye(4)),
                filename,
            )

        elif map_format == "gii":
            gifti_image = nib.gifti.GiftiImage()
            gifti_image.add_gifti_data_array(
                nib.gifti.GiftiDataArray(
                    values,
                    intent="NIFTI_INTENT_SHAPE",
                    datatype="NIFTI_TYPE_FLOAT32",
                    meta={"Name": overlay_name},
                )
            )
            nib.save(gifti_image, filename)

        else:
            # FreeSurfer stores the number of faces of the surface in the header
            nib.freesurfer.write_morph_data(filename, values, fnum=self.mesh.n_cells)

        return filename

    ###############################################################################################
    def simulate_map(
        self,
        map_name: str = "thickness",
        mean: float = None,
        std: float = None,
        value_range: tuple[float, float] = None,
        smoothness: float = 1.0,
        noise: float = 0.0,
        seed: int = None,
        set_active: bool = False,
    ) -> np.ndarray:
        """
        Simulate a vertex-wise map and store it as an overlay of the surface.

        Creates a spatially smooth scalar map with one value per vertex and
        registers it through :meth:`load_scalar_maps`, so the result behaves exactly
        like a map loaded from disk and can be listed, activated, plotted, exported
        or removed with the usual methods.

        The spatial pattern is a smooth random field, and its mean, standard
        deviation and plausible range are taken from :attr:`SIMULATED_MAP_PRESETS`
        when the name matches a known measurement ('thickness', 'curv', 'sulc',
        'area', 'volume' or 'myelin'), so that ``simulate_map('thickness')``
        directly produces values in millimetres around 2.5 mm.

        Parameters
        ----------
        map_name : str, default 'thickness'
            Name under which the map is stored in the mesh point data. The preset
            is inferred from this name, so 'thickness', 'lh.curv' and
            'thickness_patient' are all recognized. Unknown names produce a
            standardized field with zero mean and unit standard deviation.

        mean : float, optional
            Target mean of the simulated values. If None, the preset value is used.

        std : float, optional
            Target standard deviation of the simulated values. If None, the preset
            value is used.

        value_range : tuple of 2 floats, optional
            ``(minimum, maximum)`` used to clip the simulated values, which keeps
            them plausible (e.g. no negative thickness). If None, the preset range
            is used. Pass ``(-np.inf, np.inf)`` to disable clipping.

        smoothness : float, default 1.0
            Spatial smoothness of the pattern. Values above 1 produce larger and
            smoother patches, values below 1 produce finer detail. Must be positive.

        noise : float, default 0.0
            Amount of spatially uncorrelated Gaussian noise added on top of the
            smooth pattern, as a fraction of ``std``. Must be non-negative.

        seed : int, optional
            Seed for the random number generator, for reproducible maps.

        set_active : bool, default False
            Whether to set the new map as the active overlay of the surface.

        Returns
        -------
        np.ndarray
            Simulated values with shape (n_vertices,), also stored in
            ``self.mesh.point_data[map_name]``.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        ValueError
            If ``map_name`` is empty or if ``std``, ``smoothness``, ``noise`` or
            ``value_range`` are invalid.

        See Also
        --------
        simulate_surface : Create a simulated surface with simulated maps.
        load_scalar_maps : Load real vertex-wise or region-wise maps.
        list_overlays : List the overlays currently attached to the surface.

        Notes
        -----
        The method works on any loaded surface, not only on simulated ones, so
        plausible synthetic maps can also be generated on a real subject or template
        mesh for testing purposes.

        The simulated values reproduce the order of magnitude and the spatial
        smoothness of real cortical measurements, but they carry no biological
        information and must never be used as real data.

        Examples
        --------
        >>> surf = Surface.simulate_surface(maps=None, seed=0)
        >>>
        >>> # Cortical thickness, using the built-in preset
        >>> thickness = surf.simulate_map('thickness', seed=1)
        >>> bool(thickness.min() > 0)
        True
        >>>
        >>> # A thinner, noisier and less smooth cortex for a simulated patient
        >>> _ = surf.simulate_map(
        ...     'thickness_patient', mean=2.1, std=0.4, smoothness=0.6,
        ...     noise=0.15, seed=2
        ... )
        >>>
        >>> # An arbitrary standardized field, named freely
        >>> _ = surf.simulate_map('my_effect_size', set_active=True, seed=3)
        >>>
        >>> # Plot the simulated map
        >>> surf.plot(maps='thickness', cmap='inferno')  # doctest: +SKIP
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        if not isinstance(map_name, str) or not map_name.strip():
            raise ValueError("map_name must be a non-empty string")

        map_name = map_name.strip()

        # ------------------------------------------------------------------ #
        # Resolve the preset values
        # ------------------------------------------------------------------ #
        preset_mean, preset_std, preset_range = self.SIMULATED_MAP_PRESETS.get(
            self._infer_map_type(map_name), (0.0, 1.0, None)
        )

        mean = float(preset_mean) if mean is None else float(mean)
        std = float(preset_std) if std is None else float(std)
        if std < 0:
            raise ValueError(f"std must be non-negative, got {std}")

        if value_range is None:
            value_range = preset_range

        if value_range is not None:
            value_range = tuple(float(value) for value in value_range)
            if len(value_range) != 2 or value_range[0] > value_range[1]:
                raise ValueError(
                    "value_range must be a (minimum, maximum) pair with "
                    f"minimum <= maximum, got {value_range}"
                )

        if smoothness <= 0:
            raise ValueError(f"smoothness must be positive, got {smoothness}")

        if noise < 0:
            raise ValueError(f"noise must be non-negative, got {noise}")

        # ------------------------------------------------------------------ #
        # Generate the values and store them as a regular overlay
        # ------------------------------------------------------------------ #
        rng = np.random.default_rng(seed)
        n_vertices = self.mesh.n_points

        values = mean + std * self._simulate_random_field(
            self.get_vertices(),
            freq_range=(2.0 / smoothness, 8.0 / smoothness),
            seed=rng,
        )

        if noise > 0:
            values = values + rng.normal(0.0, noise * std, size=n_vertices)

        if value_range is not None:
            values = np.clip(values, value_range[0], value_range[1])

        values = np.ascontiguousarray(values, dtype=np.float32)

        # Reuse the regular loading path so the overlay is registered exactly like
        # a map read from a file
        self.load_scalar_maps(values, maps_names=[map_name])

        if set_active:
            self.set_active_overlay(map_name)

        return values

    ###############################################################################################
    @classmethod
    def _infer_map_type(cls, map_name: str) -> str:
        """
        Infer the type of a simulated map from its name.

        Parameters
        ----------
        map_name : str
            Name of the map, possibly prefixed by a hemisphere or completed with
            extra words (e.g. 'lh.thickness', 'curv.fwhm5', 'sulcal_depth').

        Returns
        -------
        str
            Key of :attr:`SIMULATED_MAP_PRESETS` matching the name, or 'unknown'
            when no known measurement can be recognized.

        Notes
        -----
        Internal helper used by :meth:`simulate_map`. The name is lowercased and
        split on dots, dashes, underscores and spaces; the first token matching a
        known measurement wins, so free-form names such as 'my_thickness_map' are
        still resolved correctly.
        """

        aliases = {
            "thick": "thickness",
            "curvature": "curv",
            "sulcal": "sulc",
            "sulcaldepth": "sulc",
            "depth": "sulc",
            "vol": "volume",
            "t1t2": "myelin",
            "t1t2ratio": "myelin",
        }

        cleaned = str(map_name).strip().lower()

        tokens = [cleaned] + [
            token
            for token in cleaned.replace(".", " ")
            .replace("-", " ")
            .replace("_", " ")
            .split()
            if token
        ]

        for token in tokens:
            if token in cls.SIMULATED_MAP_PRESETS:
                return token
            if token in aliases:
                return aliases[token]

        return "unknown"

    ###############################################################################################
    @staticmethod
    def _simulate_random_field(
        points: np.ndarray,
        n_components: int = 64,
        freq_range: tuple[float, float] = (2.0, 8.0),
        seed: int | np.random.Generator = None,
    ) -> np.ndarray:
        """
        Generate a smooth, band-limited random scalar field over a set of points.

        The field is a sum of random plane waves with random directions,
        frequencies and phases, and with amplitudes decaying as 1/f so that the low
        spatial frequencies dominate. This produces a spatially autocorrelated
        pattern similar to the large-scale structure of cortical maps.

        Parameters
        ----------
        points : np.ndarray
            Coordinates with shape (n_points, 3).

        n_components : int, default 64
            Number of plane waves summed to build the field. More components give a
            richer, less repetitive pattern.

        freq_range : tuple of 2 floats, default (2.0, 8.0)
            Minimum and maximum spatial frequency of the plane waves, in cycles
            across the radius of the point cloud.

        seed : int or np.random.Generator, optional
            Seed or generator controlling the random directions, frequencies and
            phases.

        Returns
        -------
        np.ndarray
            Field values with shape (n_points,), with zero mean and unit standard
            deviation.

        Raises
        ------
        ValueError
            If ``freq_range`` does not satisfy ``0 < minimum <= maximum``.

        Notes
        -----
        Internal helper used by :meth:`simulate_map`. The coordinates are
        normalized to a unit ball, so the frequencies are independent of the
        physical size of the surface.
        """

        f_min, f_max = (float(freq_range[0]), float(freq_range[1]))
        if not 0 < f_min <= f_max:
            raise ValueError(
                f"freq_range must satisfy 0 < minimum <= maximum, got {freq_range}"
            )

        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )

        points = np.asarray(points, dtype=np.float64)

        centered = points - points.mean(axis=0)
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
        if scale == 0:
            return np.zeros(len(points), dtype=np.float64)
        unit_points = centered / scale

        n_components = max(int(n_components), 1)

        # Random propagation directions, uniformly distributed on the sphere
        directions = rng.normal(size=(n_components, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)

        frequencies = rng.uniform(f_min, f_max, size=n_components)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_components)

        # 1/f amplitude spectrum: the coarse components carry most of the energy
        amplitudes = rng.normal(size=n_components) / frequencies

        field = (
            np.cos(
                (unit_points @ directions.T) * frequencies[np.newaxis, :] * np.pi
                + phases
            )
            @ amplitudes
        )

        field -= field.mean()
        std = float(field.std())

        return field / std if std > 0 else field

    ###############################################################################################
    def separate_mesh_components(
        self,
        component_labels: str | None = "components",
        labels_to_extract: list[int] | None = None,
        clean_mesh: bool = True,
        preserve_order: bool = False,
    ) -> list["Surface"]:
        """
        Separate a mesh into independent submeshes based on connected component labels.

        This method extracts disconnected components from a mesh, creating separate PolyData
        objects for each component. Each submesh contains only the vertices, faces, and
        point data belonging to that specific component.

        Parameters
        ----------
        mesh : pv.PolyData
            Input PyVista mesh containing multiple disconnected components.
            Must be a triangulated surface mesh (PolyData).

        component_labels : str, default="components"
            Name of the point data array containing component labels for each vertex.
            This array should contain integer labels identifying which component
            each vertex belongs to.

        labels_to_extract : List[int], optional
            Specific component labels to extract. If None, extracts all unique
            labels found in the component_labels array. Use this to extract
            only specific components of interest.

        clean_mesh : bool, default=True
            If True, removes unused vertices and ensures faces use consecutive
            vertex indices in each submesh. If False, preserves original vertex
            indices which may result in sparse vertex arrays.

        preserve_order : bool, default=False
            If True, submeshes are returned in the same order as labels_to_extract
            or sorted label order. If False, may return in arbitrary order for
            better performance.

        Returns
        -------
        List[pv.PolyData]
            List of PyVista PolyData objects, one for each connected component.
            Each submesh contains:
            - Vertices belonging to that component
            - Faces using only those vertices (with reindexed vertex references)
            - All original point data arrays, filtered for the component's vertices
            - Original mesh properties and metadata where applicable

        Raises
        ------
        TypeError
            If mesh is not a PyVista PolyData object.
        ValueError
            If component_labels field doesn't exist, contains invalid data,
            or if the mesh has no faces.
        KeyError
            If the specified component_labels field is not found in point data.

        Examples
        --------
        >>> import pyvista as pv
        >>> import numpy as np
        >>>
        >>> # Create a mesh with two disconnected triangles
        >>> points1 = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]])
        >>> points2 = np.array([[2, 0, 0], [3, 0, 0], [2.5, 1, 0]])
        >>> points = np.vstack([points1, points2])
        >>> faces1 = np.array([[3, 0, 1, 2]])  # First triangle
        >>> faces2 = np.array([[3, 3, 4, 5]])  # Second triangle
        >>> faces = np.vstack([faces1, faces2])
        >>>
        >>> mesh = pv.PolyData(points, faces)
        >>>
        >>> # Add component labels (would normally come from connected_components)
        >>> mesh.point_data["components"] = np.array([1, 1, 1, 2, 2, 2])
        >>> mesh.point_data["temperature"] = np.random.rand(6)  # Additional data
        >>>
        >>> # Separate into independent meshes
        >>> submeshes = separate_mesh_components(mesh)
        >>> print(f"Original mesh: {mesh.n_points} points, {mesh.n_faces} faces")
        >>> for i, submesh in enumerate(submeshes):
        ...     comp_label = submesh.point_data["components"][0]
        ...     print(f"Component {comp_label}: {submesh.n_points} points, {submesh.n_faces} faces")
        Original mesh: 6 points, 2 faces
        Component 1: 3 points, 1 faces
        Component 2: 3 points, 1 faces

        >>> # Extract only specific components
        >>> component_1_only = separate_mesh_components(mesh, labels_to_extract=[1])
        >>> print(f"Component 1 only: {len(component_1_only)} submesh(es)")
        Component 1 only: 1 submesh(es)

        >>> # Check that point data is preserved
        >>> original_temp = mesh.point_data["temperature"]
        >>> submesh_temps = [sm.point_data["temperature"] for sm in submeshes]
        >>> print("Temperature data preserved in submeshes:",
        ...       len(submesh_temps[0]), len(submesh_temps[1]))
        Temperature data preserved in submeshes: 3 3

        Notes
        -----
        - Only triangular faces are currently supported
        - Point data arrays are automatically filtered and copied to submeshes
        - Cell data is not preserved as faces are restructured
        - Vertex indices in faces are automatically remapped to be consecutive
        - Empty components (no faces) are excluded from results
        """

        from . import networktools as cltnet

        if "components" not in self.mesh.point_data:
            # Get the edges from the surface.
            edges = self.get_edges()
            print(f"Number of edges in the surface: {len(edges)}")

            csr_graph = cltnet.edges_to_csr(edges, n_vertices=self.mesh.n_points)
            n_components, labels, sizes = cltnet.connected_components(csr_graph)
            self.mesh.point_data["components"] = labels[:, 1]

            # n_components = len(np.unique(labels))
            colors = cltcol.create_distinguishable_colors(n_components)

            ctab = cltcol.colors_to_table(colors, alpha_values=255)
            new_labels = np.zeros_like(labels[:, 1], dtype=np.int32)

            # Reassign labels to match color indices
            for i in range(n_components):
                new_labels[labels[:, 1] == i] = ctab[i, 4]  # Start labels from 1
            self.mesh.point_data["components"] = new_labels

            struct_names = [f"component_{i}" for i in range(n_components)]

            self.colortables["components"] = create_surface_colortable(
                colors=colors, struct_names=struct_names
            )

        mesh = self.mesh

        # Input validation
        if not isinstance(mesh, pv.PolyData):
            raise TypeError("Input mesh must be a PyVista PolyData object")

        if mesh.n_cells == 0:
            raise ValueError("Mesh must contain faces")

        if component_labels not in mesh.point_data:
            raise KeyError(
                f"Component labels '{component_labels}' not found in mesh point data. "
                f"Available arrays: {list(mesh.point_data.keys())}"
            )

        # Get component labels
        labels = mesh.point_data[component_labels]
        if labels.ndim != 1 or len(labels) != mesh.n_points:
            raise ValueError(
                f"Component labels must be a 1D array with length {mesh.n_points}"
            )

        # Determine which labels to extract
        if labels_to_extract is None:
            unique_labels = np.unique(labels)
            if preserve_order:
                unique_labels = np.sort(unique_labels)
            labels_to_extract = unique_labels.tolist()

        # Get faces as numpy array
        if mesh.faces.size == 0:
            raise ValueError("Mesh contains no faces")

        # Convert PyVista faces format to standard format
        # PyVista format: [n_vertices, v0, v1, v2, n_vertices, v3, v4, v5, ...]
        faces_data = mesh.faces.reshape(-1, 4)  # Assuming triangular faces
        if not np.all(faces_data[:, 0] == 3):
            warnings.warn(
                "Non-triangular faces detected. Only triangular faces are supported.",
                UserWarning,
                stacklevel=2,
            )

        triangle_faces = faces_data[:, 1:4]  # Extract vertex indices only

        if component_labels in self.colortables:
            colortable = True
        else:
            colortable = False

        submeshes = []

        for label in labels_to_extract:
            # Find vertices belonging to this component
            vertex_mask = labels == label
            vertex_indices = np.where(vertex_mask)[0]

            if len(vertex_indices) == 0:
                warnings.warn(
                    f"No vertices found for component label {label}",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Find faces that use only vertices from this component
            face_mask = np.all(np.isin(triangle_faces, vertex_indices), axis=1)
            component_faces = triangle_faces[face_mask]

            if len(component_faces) == 0:
                warnings.warn(
                    f"No faces found for component label {label}",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Extract vertices and create vertex mapping
            component_points = mesh.points[vertex_indices]

            if clean_mesh:
                # Create mapping from old vertex indices to new consecutive indices
                old_to_new_idx = {
                    old_idx: new_idx for new_idx, old_idx in enumerate(vertex_indices)
                }

                # Remap face vertex indices to new consecutive indices
                remapped_faces = np.array(
                    [
                        [
                            old_to_new_idx[face[0]],
                            old_to_new_idx[face[1]],
                            old_to_new_idx[face[2]],
                        ]
                        for face in component_faces
                    ]
                )
            else:
                # Keep original vertex indices, but create a sparse points array
                max_vertex_idx = np.max(vertex_indices)
                sparse_points = np.zeros((max_vertex_idx + 1, 3))
                sparse_points[vertex_indices] = component_points
                component_points = sparse_points
                remapped_faces = component_faces

            # Convert faces back to PyVista format
            n_faces = len(remapped_faces)
            pyvista_faces = np.column_stack(
                [
                    np.full(n_faces, 3),  # Number of vertices per face (triangles)
                    remapped_faces,
                ]
            ).ravel()

            # Create new submesh
            submesh = pv.PolyData(component_points, pyvista_faces)

            # Copy all point data arrays for this component
            for array_name, array_data in mesh.point_data.items():
                if clean_mesh:
                    # Extract data for selected vertices only
                    submesh.point_data[array_name] = array_data[vertex_indices]
                else:
                    # Create sparse array matching the sparse points
                    if array_data.ndim == 1:
                        sparse_data = np.zeros(max_vertex_idx + 1)
                        sparse_data[vertex_indices] = array_data[vertex_indices]
                    else:
                        sparse_data = np.zeros(
                            (max_vertex_idx + 1, array_data.shape[1])
                        )
                        sparse_data[vertex_indices] = array_data[vertex_indices]
                    submesh.point_data[array_name] = sparse_data

            # Copy mesh metadata
            if hasattr(mesh, "field_data"):
                submesh.field_data.update(mesh.field_data)

            subsurf_obj = Surface(submesh, name=f"{self.name}_component_{int(label)}")
            if colortable:
                # Copy colortable if it exists for the component_labels

                tmp_ctab = copy.deepcopy(self.colortables[component_labels])
                index = np.where(tmp_ctab["color_table"][:, 4] == label)[0]
                if len(index) > 0:
                    tmp_ctab["color_table"] = tmp_ctab["color_table"][index, :]
                    tmp_ctab["names"] = [tmp_ctab["names"][index[0]]]

                    # Name the sub-surface after its region in the colortable
                    subsurf_obj.name = f"{self.name}_{tmp_ctab['names'][0]}"
                else:
                    single_color_ctab = cltcol.colors_to_table(
                        np.array([[240, 240, 240]]), alpha_values=255
                    )
                    tmp_ctab["color_table"] = single_color_ctab
                    tmp_ctab["names"] = [f"component_{int(single_color_ctab[0, 4])}"]

                subsurf_obj.colortables[component_labels] = tmp_ctab

            submeshes.append(subsurf_obj)

        if preserve_order:
            # Sort submeshes by component label to maintain order
            submeshes.sort(key=lambda sm: sm.mesh.point_data[component_labels][0])

        return submeshes

    ###############################################################################################
    def list_overlays(self) -> dict[str, str]:
        """
        List all available surface overlays and their data types.

        Categorizes loaded data based on array dimensions and properties to
        identify scalar maps, color data, normals, and other overlay types.

        Returns
        -------
        dict
            Dictionary mapping overlay names to their types:
            - 'scalar': 1D arrays of scalar values per vertex
            - 'color': 2D arrays with RGB color values (shape: n_vertices, 3)
            - 'normals': 2D arrays with unit normal vectors (shape: n_vertices, 3)
            - 'unknown': Arrays with other dimensions or unrecognized format

        Notes
        -----
        Automatically detects data type based on:
        - 1D arrays: Classified as scalar data
        - 2D arrays with 3 columns: Checked for unit vectors (normals) vs colors
        - Other dimensions: Classified as unknown

        Normal vectors are identified by having unit length (norm ≈ 1) and
        containing negative values.

        Examples
        --------
        >>> # Load various data types
        >>> surface.load_scalar_maps('thickness.mgh', 'thickness')
        >>> surface.load_annotation('aparc.annot', 'aparc')
        >>> surface.compute_normals()
        >>>
        >>> # List all overlays
        >>> overlays = surface.list_overlays()
        >>> print(overlays)
        {'surface': 'color', 'thickness': 'scalar', 'aparc': 'scalar', 'Normals': 'normals'}
        >>>
        >>> # Filter for scalar maps only
        >>> scalar_maps = {k: v for k, v in overlays.items() if v == 'scalar'}
        >>> print(f"Available scalar maps: {list(scalar_maps.keys())}")
        """

        overlays = {}

        for key in self.mesh.point_data.keys():
            tmp = self.mesh.point_data[key]
            if isinstance(tmp, np.ndarray) and tmp.ndim == 1:

                # If it's a 1D array, but has a color table, treat it as scalar with colortable
                if key in self.colortables:
                    overlays[key] = "scalar_with_colortable"
                else:
                    overlays[key] = "scalar"

            elif isinstance(tmp, np.ndarray) and tmp.ndim == 2:
                if tmp.shape[1] == 3:
                    # If there are negative values and the norm is equal to 1, it's likely normals
                    if np.all(np.round(np.linalg.norm(tmp, axis=1)) == 1) and np.any(
                        tmp < 0
                    ):
                        overlays[key] = "normals"
                    else:
                        overlays[key] = "color"

                elif tmp.shape[1] == 4:
                    overlays[key] = "color_with_alpha"

                else:
                    overlays[key] = "unknown"

        return overlays

    ##############################################################################################
    def set_active_overlay(self, overlay_name: str) -> None:
        """
        Set the active overlay for visualization.

        Parameters
        ----------
        overlay_name : str
            Name of the overlay to set as active

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the specified overlay is not found in mesh point data

        Examples
        --------
        >>> surface.set_active_overlay("thickness")
        >>> surface.set_active_overlay("aparc")
        """
        if overlay_name not in self.mesh.point_data:
            raise ValueError(f"Overlay '{overlay_name}' not found in mesh point data")

        self.mesh.set_active_scalars(overlay_name)
        self.active_scalar = overlay_name

    ##############################################################################################
    def remove_overlay(self, overlay_name: str) -> None:
        """
        Set the active overlay for visualization.

        Designates which data array should be used as the primary scalar field
        for coloring and visualization in PyVista plots. This affects how the
        surface is colored when rendered.

        Parameters
        ----------
        overlay_name : str
            Name of the overlay to set as active. Must exist in mesh point data.

        Raises
        ------
        ValueError
            If the specified overlay is not found in mesh point data.

        Notes
        -----
        The active overlay determines which data is used for:
        - Surface coloring in visualizations
        - Colormap application
        - Scalar value display in interactive plots

        PyVista uses the active scalars for automatic coloring unless
        explicitly overridden in visualization methods.

        Examples
        --------
        >>> # Set thickness as active for visualization
        >>> surface.set_active_overlay('thickness')
        >>>
        >>> # Switch to parcellation display
        >>> surface.set_active_overlay('aparc')
        >>>
        >>> # Check available overlays first
        >>> overlays = surface.list_overlays()
        >>> if 'curvature' in overlays:
        ...     surface.set_active_overlay('curvature')
        """

        # Check if overlay exists
        if (
            overlay_name not in self.mesh.point_data
            and overlay_name not in self.colortables
        ):
            raise ValueError(f"Overlay '{overlay_name}' not found")

        # Remove from mesh point data
        if overlay_name in self.mesh.point_data:
            del self.mesh.point_data[overlay_name]

        # Remove from colortables storage
        if overlay_name in self.colortables:
            del self.colortables[overlay_name]

        # If this was the active scalar, reset to surface default
        try:
            active_scalars = self.mesh.active_scalars_name
            if active_scalars == overlay_name:
                if "default" in self.mesh.point_data:
                    self.mesh.set_active_scalars("default")
                else:
                    # Find the first available overlay
                    remaining_overlays = list(self.mesh.point_data.keys())
                    if remaining_overlays:
                        self.mesh.set_active_scalars(remaining_overlays[0])
        except Exception:
            # If there's any issue with active scalars, just continue
            pass

    ##############################################################################################
    def copy_maps(
        self, source: "Surface", maps: str | list[str], overwrite: bool = False
    ) -> list[str]:
        """
        Copy maps (and their colortables) from another surface with the same vertices.

        Parameters
        ----------
        source : Surface
            Surface the maps are copied from. It must have the same number of vertices.

        maps : str or list of str
            Name(s) of the maps to copy.

        overwrite : bool, default False
            If False, the maps that already exist in this surface are not copied.

        Returns
        -------
        list of str
            Names of the maps that were copied.

        Raises
        ------
        ValueError
            If the number of vertices differs or a map is not in the source surface.

        Examples
        --------
        >>> white.copy_maps(pial, ["thickness", "aparc"])
        ['thickness', 'aparc']
        """

        if source.mesh.n_points != self.mesh.n_points:
            raise ValueError(
                f"The source surface has {source.mesh.n_points} vertices and this one "
                f"{self.mesh.n_points}"
            )

        maps = cltmisc.to_list(maps)
        missing = [m for m in maps if m not in source.mesh.point_data]
        if missing:
            raise ValueError(f"Maps not found in the source surface: {missing}")

        copied = []
        for map_name in maps:
            if map_name in self.mesh.point_data and not overwrite:
                continue

            self.mesh.point_data[map_name] = np.array(source.mesh.point_data[map_name])

            # The colortable goes with the map; an old one would not match the new values
            if map_name in source.colortables:
                self.colortables[map_name] = copy.deepcopy(source.colortables[map_name])
            else:
                self.colortables.pop(map_name, None)

            copied.append(map_name)

        return copied

    ##############################################################################################
    def get_overlay_info(self, overlay_name: str) -> dict:
        """
        Get information about a specific surface overlay.

        Parameters
        ----------
        overlay_name : str
            Name of the overlay to query.

        Returns
        -------
        Dict
            Dictionary containing overlay metadata with keys:

            - 'name' : str
                Name of the overlay.
            - 'data_shape' : tuple
                Shape of the overlay data array.
            - 'data_type' : str
                NumPy data type of the overlay values.
            - 'has_colortable' : bool
                Whether the overlay has an associated color table.
            - 'num_regions' : int, optional
                Number of regions (if parcellation overlay).
            - 'region_names' : list of str, optional
                Names of regions (if parcellation overlay).
            - 'has_annot_object' : bool, optional
                Whether annotation object is available (if parcellation overlay).

        Raises
        ------
        ValueError
            If the overlay is not found.

        Examples
        --------
        >>> surface = Surface()
        >>> info = surface.get_overlay_info("aparc")
        >>> print(f"Overlay has {info['num_regions']} regions")
        >>> print(f"Data type: {info['data_type']}")
        """

        if overlay_name not in self.mesh.point_data:
            print(f"Overlay '{overlay_name}' not found")
            info = {
                "name": overlay_name,
                "data_shape": None,
                "data_type": None,
                "has_colortable": False,
            }
        else:
            info = {
                "name": overlay_name,
                "data_shape": self.mesh.point_data[overlay_name].shape,
                "data_type": str(self.mesh.point_data[overlay_name].dtype),
                "has_colortable": overlay_name in self.colortables,
            }

            # Add colortable info if available
            if overlay_name in self.colortables:
                ctable_info = self.colortables[overlay_name]
                info["num_regions"] = len(ctable_info["names"])
                info["region_names"] = ctable_info["names"]
                info["has_annot_object"] = "annot_object" in ctable_info

        return info

    ##############################################################################################
    def get_region_vertices(self, parc_name: str, region_name: str) -> np.ndarray:
        """
        Get vertices indices for a specific region in a parcellation.

        Parameters
        ----------
        parc_name : str
            Name of the parcellation

        region_name : str
            Name of the region

        Returns
        -------
        np.ndarray
            Array of vertices indices belonging to the region

        Raises
        ------
        ValueError
            If the parcellation is not found

        ValueError
            If the region is not found in the parcellation

        Examples
        --------
        >>> # Get vertices in the precentral gyrus
        >>> vertices = surface.get_region_vertices("aparc", "precentral")
        >>> print(f"Precentral region has {len(vertices)} vertices")
        >>>
        >>> # Get all vertices in superior frontal region
        >>> vertices = surface.get_region_vertices("aparc", "superiorfrontal")
        """
        if parc_name not in self.colortables:
            raise ValueError(f"Parcellation '{parc_name}' not found")

        # Fallback to manual lookup
        if region_name not in self.colortables[parc_name]["names"]:
            raise ValueError(
                f"Region '{region_name}' not found in parcellation '{parc_name}'"
            )

        # Find the label value for this region
        region_idx = self.colortables[parc_name]["names"].index(region_name)
        label_value = self.colortables[parc_name]["color_table"][region_idx, 4]

        # Get vertices with this label
        labels = self.mesh.point_data[parc_name]
        return np.where(labels == label_value)[0]

    ##############################################################################################
    def get_vertexwise_colors(
        self,
        overlay_name: str = "default",
        colormap: str = "viridis",
        vmin: np.float64 = None,
        vmax: np.float64 = None,
        range_min: np.float64 = None,
        range_max: np.float64 = None,
        range_color: tuple = (128, 128, 128, 255),
    ) -> np.ndarray:
        """
        Compute vertices colors for visualization based on the specified overlay.

        This method processes the overlay data and creates appropriate vertices colors
        for visualization, handling both scalar data (with colormaps) and
        categorical data (with discrete color tables).

        Parameters
        ----------
        overlay_name : str, optional
            Name of the overlay to visualize. If None, the first available overlay is used.

        colormap : str, optional
            Colormap to use for scalar overlays. If None, uses parcellation color table
            for categorical data or 'viridis' for scalar data.

        vmin : np.float64, optional
            Minimum value for scaling the colormap. If None, uses the minimum value of the overlay

        vmax : np.float64, optional
            Maximum value for scaling the colormap. If None, uses the maximum value of the overlay
        If both vmin and vmax are None, the colormap will be applied to the full range of the overlay values.
        If both are provided, they will be used to scale the colormap.

        range_min : np.float64, optional
            Minimum value for defining a special color range. Values below this will be colored with range_color

        range_max : np.float64, optional
            Maximum value for defining a special color range. Values above this will be colored with range_color

        range_color : Tuple, optional
            RGBA color to use for values outside the defined range (range_min, range_max)

        Returns
        -------
        vertices_colors : np.ndarray
            Array of RGBA colors for each vertex in the mesh.

        Raises
        ------
        ValueError
            If the specified overlay is not found in the mesh point data

        ValueError
            If no overlays are available

        Notes
        -----
        This method sets the vertices colors based on the specified overlay.


        Examples
        --------
        >>> # Prepare colors for a parcellation (uses discrete colors)
        >>> surface.get_vertexwise_colors(overlay_name="aparc")
        >>>
        >>> # Prepare colors for scalar data with custom colormap
        >>> surface.get_vertexwise_colors(overlay_name="thickness", colormap="hot")
        >>>
        >>> # Prepare colors for the surface overlay
        >>> surface.get_vertexwise_colors()
        """

        # Get the list of overlays
        overlay_dict = self.list_overlays()

        # If the dictionary is empty
        overlays = list(overlay_dict.keys())
        if overlay_name is None:
            overlay_name = overlays[0] if overlay_dict else None

        if overlay_name not in overlays:
            raise ValueError(
                f"Overlay '{overlay_name}' not found. Available overlays: {', '.join(overlays)}"
            )

        # Getting the values of the overlay
        vertex_values = self.mesh.point_data[overlay_name]

        # if colortables is an attribute of the class, use it
        if hasattr(self, "colortables"):
            dict_ctables = self.colortables

            # Check if the overlay is on the colortables
            if overlay_name in dict_ctables.keys():
                # Use the colortable associated with the parcellation

                vertices_colors = cltcol.get_colors_from_colortable(
                    vertex_values, self.colortables[overlay_name]["color_table"]
                )
            else:
                # Use the colormap for scalar data
                vertices_colors = cltcol.values2colors(
                    vertex_values,
                    cmap=colormap,
                    output_format="rgb",
                    vmin=vmin,
                    vmax=vmax,
                    range_min=range_min,
                    range_max=range_max,
                    range_color=range_color,
                )
        else:
            vertices_colors = cltcol.values2colors(
                vertex_values,
                cmap=colormap,
                output_format="rgb",
                vmin=vmin,
                vmax=vmax,
                range_min=range_min,
                range_max=range_max,
                range_color=range_color,
            )

        return vertices_colors

    ##############################################################################################
    def prepare_colors(
        self,
        overlay_name: str = None,
        cmap: str = "viridis",
        vmin: np.float64 = None,
        vmax: np.float64 = None,
        range_min: np.float64 = None,
        range_max: np.float64 = None,
        range_color: tuple = (128, 128, 128, 255),
    ) -> None:
        """
        Prepare vertices colors for visualization based on the specified overlay.

        This method processes the overlay data and creates appropriate vertices colors
        for visualization, handling both scalar data (with colormaps) and
        categorical data (with discrete color tables).

        Parameters
        ----------
        overlay_name : str, optional
            Name of the overlay to visualize. If None, the first available overlay is used.

        cmap : str, optional
            Colormap to use for scalar overlays. If None, uses parcellation color table
            for categorical data or 'viridis' for scalar data.

        vmin : np.float64, optional
            Minimum value for scaling the colormap. If None, uses the minimum value of the overlay

        vmax : np.float64, optional
            Maximum value for scaling the colormap. If None, uses the maximum value of the overlay
        If both vmin and vmax are None, the colormap will be applied to the full range of the overlay values.
        If both are provided, they will be used to scale the colormap.

        range_min : np.float64, optional
            Minimum value for defining a special color range. Values below this will be colored with range_color

        range_max : np.float64, optional
            Maximum value for defining a special color range. Values above this will be colored with range_color

        range_color : Tuple, optional
            RGBA color to use for values outside the defined range (range_min, range_max)

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the specified overlay is not found in the mesh point data
        ValueError
            If no overlays are available

        Notes
        -----
        This method sets the vertices colors in the mesh based on the specified overlay.
        The colors are stored in the mesh's point_data under the key "RGB"
        and set as the active scalars for visualization.

        Examples
        --------
        >>> # Prepare colors for a parcellation (uses discrete colors)
        >>> surface.prepare_colors(overlay_name="aparc")
        >>>
        >>> # Prepare colors for scalar data with custom colormap
        >>> surface.prepare_colors(overlay_name="thickness", cmap="hot")
        >>>
        >>> # Prepare colors for first available overlay
        >>> surface.prepare_colors()
        """

        # Resolve the overlay name. If it is not supplied, the active overlay is
        # used and, if it is not available, the first overlay of the mesh.
        if overlay_name is None:
            overlays = list(self.mesh.point_data.keys())
            if not overlays:
                raise ValueError("No overlays available in the surface point_data")

            overlay_name = (
                self.active_scalar if self.active_scalar in overlays else overlays[0]
            )

        if overlay_name not in self.mesh.point_data:
            raise ValueError(
                f"Data array '{overlay_name}' not found in surface point_data"
            )

        # Getting the minimum and maximum values of the overlay
        if vmin is None:
            vmin = np.min(self.mesh.point_data[overlay_name])

        if vmax is None:
            vmax = np.max(self.mesh.point_data[overlay_name])

        try:
            # Setting NaNs and infinities to zero
            vertex_values = self.mesh.point_data[overlay_name]
            vertex_values = np.nan_to_num(
                vertex_values,
                nan=0.0,
            )  # Handle NaNs and infinities
            self.mesh.point_data[overlay_name] = vertex_values

        except KeyError as err:
            raise ValueError(
                f"Data array '{overlay_name}' not found in surface point_data"
            ) from err

        # Apply colors to mesh data
        self.mesh.point_data["rgba"] = self.get_vertexwise_colors(
            overlay_name, cmap, vmin, vmax, range_min, range_max, range_color
        )

    ##############################################################################################
    def add_surface(self, surf2add: Union["str", "Path", "Surface"]) -> "Surface":
        """
        Merge this surface with others into a single surface.

        This method merges multiple Surface objects by combining their geometries
        and point data. Only point_data fields that are present in ALL surfaces
        are retained in the merged result.

        Parameters
        ----------
        surf2add : str, Path or Surface
            Surface to add. It can be a file path (str or Path) to a surface file
            or another Surface object. If a file path is provided, it will be loaded.

        Returns
        -------
        Surface
            New merged Surface object with hemisphere set to "unknown"

        Raises
        ------
        TypeError
            If surfaces is not a list or contains non-Surface objects
        ValueError
            If the surfaces list is empty

        Examples
        --------
        >>> # Merge left and right hemisphere surfaces
        >>> lh_surf = Surface("lh.pial")
        >>> rh_surf = Surface("rh.pial")
        >>> merged = lh_surf.add_surface([rh_surf])
        >>> print(f"Merged surface has {merged.mesh.n_points} vertices")
        >>>
        >>> # Merge multiple surfaces from file paths
        >>> surf1 = Surface("surface1.pial")
        >>> merged = surf1.add_surface("surface2.pial")
        """

        if isinstance(surf2add, (str, Path)):

            if isinstance(surf2add, str):
                if not os.path.isfile(surf2add):
                    raise FileNotFoundError(f"File '{surf2add}' not found")

            elif isinstance(surf2add, Path):
                # Check if Path is valid
                if not surf2add.exists():
                    raise FileNotFoundError(f"Path '{str(surf2add)}' does not exist")
                if not surf2add.is_file():
                    raise ValueError(f"Path '{str(surf2add)}' is not a file")

            # Load the surface from file
            surf2add = [Surface(surf2add)]

        elif isinstance(surf2add, Surface):
            surf2add = [surf2add]

        if len(surf2add) == 0:
            raise ValueError("surfaces list cannot be empty")

        # Check that all items in the list are Surface objects
        for i, surf in enumerate(surf2add):
            if not isinstance(surf, Surface) and not isinstance(surf, str):
                raise TypeError(f"Item at index {i} is not a Surface object")

        # Include this surface in the list
        all_surfaces = [self] + surf2add

        # Find common point_data fields across all surfaces
        common_fields = None
        for surf in all_surfaces:
            current_fields = set(surf.mesh.point_data.keys())
            if common_fields is None:
                common_fields = current_fields
            else:
                common_fields = common_fields.intersection(current_fields)

        # Convert to list for consistent ordering
        common_fields = list(common_fields)

        # Prepare meshes with only common fields
        meshes_to_merge = []
        for surf in all_surfaces:
            # Create a copy of the mesh
            mesh_copy = copy.deepcopy(surf.mesh)

            # Remove point_data fields that are not common
            fields_to_remove = set(mesh_copy.point_data.keys()) - set(common_fields)
            for field in fields_to_remove:
                del mesh_copy.point_data[field]

            meshes_to_merge.append(mesh_copy)

        # Merge all meshes using PyVista
        if len(meshes_to_merge) == 1:
            merged_mesh = meshes_to_merge[0]
        else:
            merged_mesh = pv.merge(meshes_to_merge)

        # Create new Surface object without calling __init__
        merged_surface = Surface.__new__(Surface)
        merged_surface.mesh = merged_mesh
        merged_surface.hemi = "unknown"
        merged_surface.name = "merged_surface"
        merged_surface.surf = "merged_surface"

        # Merge colortables - only keep those for common fields
        merged_colortables = {}
        for surf in all_surfaces:
            for key, value in surf.colortables.items():
                if key in common_fields:
                    # If key already exists, keep the first one encountered
                    if key not in merged_colortables:
                        # Deep copy the colortable data to avoid reference issues
                        if isinstance(value, dict):
                            merged_colortables[key] = {}
                            for k, v in value.items():
                                if isinstance(v, (list, np.ndarray)):
                                    merged_colortables[key][k] = v.copy()
                                else:
                                    merged_colortables[key][k] = v
                        else:
                            merged_colortables[key] = value

        merged_surface.colortables = merged_colortables
        merged_surface.active_scalar = self.active_scalar

        return merged_surface

    #############################################################################################
    def map_volume_to_surface(
        self,
        image: str | np.ndarray | nib.Nifti1Image,
        method: str = "nilearn",
        interp_method: str = "linear",
        overlay_name: str = None,
    ) -> np.ndarray:
        """
        Map volumetric neuroimaging data onto a surface mesh.

        This function projects 3D or 4D volumetric data (e.g., structural or functional
        MRI) onto vertices of a surface mesh using spatial interpolation.
        It supports multiple projection methods and can handle both file paths and
        in-memory data arrays.

        Parameters
        ----------
        image : str, np.ndarray, or nibabel.Nifti1Image
            Input volumetric data to project. Can be:
            - String: File path to NIfTI image (.nii, .nii.gz, .mgz)
            - Path: Path object to NIfTI image
            - numpy.ndarray: 3D or 4D array of volumetric data
            - nibabel.Nifti1Image: Loaded NIfTI image object

        method : str, default "nilearn"
            Projection method to use:
            - "nilearn": Uses nilearn.surface.vol_to_surf (recommended for neuroimaging)
            - "clabtoolkit": Uses clabtoolkit interpolation functions

        interp_method : str, default "linear"
            Interpolation method:
            - "linear": Trilinear interpolation (smooth, good for continuous data)
            - "nearest": Nearest-neighbor interpolation (preserves discrete values)

        overlay_name : str, optional
            Name to store projected data in surf_obj.mesh.point_data dictionary.
            Only used with method="clabtoolkit". If None, data is not stored.

        Returns
        -------
        np.ndarray
            Projected surface data:
            - For 3D input: 1D array of shape (n_vertices,)
            - For 4D input: 2D array of shape (n_vertices, n_timepoints)
            Values correspond to interpolated intensity at each surface vertex.

        Raises
        ------
        FileNotFoundError
            If image file path does not exist.

        ValueError
            If image format is unsupported or has incompatible dimensions.

        ImportError
            If required dependencies (nilearn) are not installed.

        RuntimeError
            If projection fails due to coordinate system mismatch.

        Notes
        -----
        **Coordinate Systems:**
        - nilearn method expects vertices in world coordinates (mm) and handles
        coordinate transformations internally using the image affine matrix
        - clabtoolkit method expects vertices in voxel coordinates and requires
        manual coordinate conversion for NIfTI images

        **Performance:**
        - nilearn is optimized for neuroimaging data and handles 4D efficiently
        - clabtoolkit may be slower for 4D data as it processes timepoints sequentially

        **4D Data Support:**
        - Both methods support 4D fMRI data (x, y, z, time)
        - Returns (vertices, timepoints) array for temporal analysis

        Examples
        --------
        Project a structural image onto cortical surface:

        >>> surface_data = map_volume_to_surface(
        ...     surf_obj,
        ...     "T1w.nii.gz",
        ...     method="nilearn"
        ... )
        >>> print(f"Projected {len(surface_data)} vertex values")

        Project 4D fMRI data for time series analysis:

        >>> fmri_surface = map_volume_to_surface(
        ...     surf_obj,
        ...     "task_fmri.nii.gz",
        ...     method="nilearn",
        ...     interp_method="linear"
        ... )
        >>> print(f"Shape: {fmri_surface.shape}")  # (vertices, timepoints)
        >>> vertex_timeseries = fmri_surface[1000, :]  # Time series for vertex 1000

        Use numpy array input with clabtoolkit method:

        >>> import numpy as np
        >>> volume_data = np.random.rand(64, 64, 30)  # Synthetic 3D data
        >>> surface_data = map_volume_to_surface(
        ...     surf_obj,
        ...     volume_data,
        ...     method="clabtoolkit",
        ...     overlay_name="random_data"
        ... )
        >>> # Data is now stored in surf_obj.mesh.point_data["random_data"]

        Compare interpolation methods:

        >>> linear_data = map_volume_to_surface(surf_obj, "mask.nii.gz",
        ...                                     interp_method="linear")
        >>> nearest_data = map_volume_to_surface(surf_obj, "mask.nii.gz",
        ...                                      interp_method="nearest")

        See Also
        --------
        nilearn.surface.vol_to_surf : Underlying nilearn projection function
        clabtoolkit.imagetools.interpolate : Underlying clabtoolkit interpolation
        """

        from . import imagetools as cltimg

        # Get surface vertices in world coordinates (mm)
        vertices = self.mesh.points
        img = None

        # Handle different input types and load data
        if isinstance(image, Path):
            image = str(image)  # Convert Path to str for nibabel

        if isinstance(image, str):
            if not os.path.isfile(image):
                raise FileNotFoundError(f"Image file not found: {image}")
            img = nib.load(image)
            scalar_data = img.get_fdata()

        elif isinstance(image, nib.Nifti1Image):
            img = image  # Fixed: use 'image' not undefined 'img'
            scalar_data = image.get_fdata()

        elif isinstance(image, np.ndarray):
            if image.ndim not in [3, 4]:
                raise ValueError("Input numpy array must be 3D or 4D")
            scalar_data = image
            # img remains None - will raise error if nilearn method selected

        else:
            raise ValueError(
                "Image must be a file path (str), nibabel.Nifti1Image object, or numpy.ndarray"
            )

        # Apply the selected projection method
        if method == "nilearn":
            if img is None:
                raise ValueError(
                    "nilearn method requires a nibabel image object with coordinate "
                    "information. Cannot use with plain numpy arrays."
                )

            try:
                from nilearn import surface as nlsurf
            except ImportError as err:
                raise ImportError(
                    "nilearn is required for this projection method. "
                    "Install with: pip install nilearn"
                ) from err

            # Get mesh faces in correct format for nilearn
            faces = self.mesh.faces.reshape(-1, 4)[:, 1:4]

            # Project using nilearn (handles coordinate conversion internally)
            interpolated_data = nlsurf.vol_to_surf(
                img,
                (vertices, faces),  # Pass vertices in mm coordinates
                interpolation=interp_method,
            )

        elif method == "clabtoolkit":
            # Convert vertices to voxel coordinates if we have spatial info
            if img is not None:
                vertices_vox = cltimg.mm2vox(vertices, img.affine)
            else:
                # Assume vertices are already in appropriate coordinate space
                vertices_vox = vertices

            if scalar_data.ndim == 4:
                # Handle 4D data by processing each timepoint
                n_timepoints = scalar_data.shape[3]
                n_vertices = len(vertices_vox)
                interpolated_data = np.zeros((n_vertices, n_timepoints))

                for t in range(n_timepoints):
                    interpolated_data[:, t] = cltimg.interpolate(
                        scalar_data[:, :, :, t],
                        vertices_vox,
                        interp_method=interp_method,
                    )
            else:
                # Handle 3D data
                interpolated_data = cltimg.interpolate(
                    scalar_data, vertices_vox, interp_method=interp_method
                )

            # Store in mesh point data if requested
            if overlay_name is not None:
                if not isinstance(overlay_name, str):
                    raise ValueError("overlay_name must be a string")
                self.mesh.point_data[overlay_name] = interpolated_data

        else:
            raise ValueError(
                f"Unknown projection method: '{method}'. "
                f"Supported methods: 'nilearn', 'clabtoolkit'"
            )

        return interpolated_data

    ##############################################################################################
    def save_surface(
        self,
        filename: str,
        format: str = "freesurfer",
        save_annotation: str = None,
        map_name: str = None,
        overwrite: bool = False,
    ) -> None:
        """
        Save the surface mesh to a file in the specified format.

        Exports the surface geometry (vertices and faces) and optionally associated
        data to various file formats including FreeSurfer, GIFTI, VTK, PLY, STL, and OBJ.

        Parameters
        ----------
        filename : str
            Output filename with or without extension. Extension will be added
            automatically if missing for some formats.

        format : str, default "freesurfer"
            Output format: 'freesurfer', 'gifti', 'vtk', 'ply', 'stl', or 'obj'.

        save_annotation : str, optional
            Path to save annotation file (for parcellation data). Only applicable
            for FreeSurfer.

        map_name : str, optional
            Name of overlay/parcellation to include with the surface data.

        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename is invalid, format is unsupported, or file exists and
            overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Examples
        --------
        >>> surface.save_surface("lh.pial.vtk", format="vtk")
        >>> surface.save_surface("cortex.ply", format="ply", overwrite=True)
        """

        if not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if not filename:
            raise ValueError("filename cannot be empty")

        # Check if the filename exists as a valid path
        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Ensure the directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        # Save the mesh using PyVista's built-in methods
        if format.lower() == "freesurfer":
            self.export_to_freesurfer(filename, save_annotation, map_name, overwrite)

        elif format.lower() == "obj":
            self.export_to_obj(filename, save_annotation, map_name, overwrite)

        elif format.lower() == "gifti":
            if not filename.lower().endswith(".gii"):
                filename += ".surf.gii"
            self.export_to_gifti(filename, save_annotation, map_name, overwrite)

        elif format.lower() in ["vtk", "ply", "stl"]:

            # Substitute the file extension to match the format
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext not in [".vtk", ".ply", ".stl"]:
                if format.lower() == "vtk":
                    filename += ".vtk"
                elif format.lower() == "ply":
                    filename += ".ply"
                elif format.lower() == "stl":
                    filename += ".stl"
                else:
                    raise ValueError(
                        f"Unsupported file format: {format}. Supported formats are 'vtk', 'ply', 'stl'."
                    )

            self.export_to_pyvista(filename, save_annotation, map_name, overwrite)
            # Print a message indicating the file was saved
            print(f"Surface saved to {filename}")

        else:
            raise ValueError(
                f"Unsupported file format: {format}. Supported formats are 'vtk', 'ply', 'stl', 'obj', 'gifti', and 'freesurfer'."
            )

    ##############################################################################################
    def export_to_obj(
        self,
        filename: str,
        save_annotation: str = None,
        map_name: str = None,
        overwrite: bool = False,
    ) -> None:
        """
        Export the surface mesh to an OBJ file format.

        Writes surface geometry as a Wavefront OBJ file, which stores vertices
        and triangular faces in a simple text format widely supported by 3D
        software and visualization tools.

        Parameters
        ----------
        filename : str
            Output filename, should end with .obj extension.

        save_annotation : str, optional
            Path to save associated annotation file in FreeSurfer format.

        map_name : str, optional
            Name of parcellation/overlay to export alongside the geometry.

        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename is invalid or file exists and overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Notes
        -----
        OBJ format uses 1-based indexing for face connectivity. The exported
        file includes vertex coordinates and triangular face definitions.

        Examples
        --------
        >>> surface.export_to_obj("brain_surface.obj")
        >>> surface.export_to_obj("lh.pial.obj", save_annotation="lh.aparc.annot", map_name="aparc")
        """

        # Validate filename
        if not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if not filename:
            raise ValueError("filename cannot be empty")

        # Check if the filename exists as a valid path
        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Ensure the directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        # If save_annotation is provided, save the annotation data
        if save_annotation is not None:
            self.export_annotation(
                filename=save_annotation, parc_name=map_name, overwrite=overwrite
            )

        vertices = self.mesh.points
        faces = self.mesh.regular_faces

        with open(filename, "w") as f:
            f.write("# OBJ file exported from Surface class\n")
            f.write(f"# Vertices: {len(vertices)}\n")
            f.write(f"# Faces: {len(faces)}\n\n")

            # Write vertices
            for vertex in vertices:
                f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")

            # Write faces (OBJ uses 1-based indexing)
            f.write("\n")
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        print(f"Surface exported to {filename}")

    ##############################################################################################
    def export_to_gifti(
        self,
        filename: str,
        save_annotation: str = None,
        map_name: str = None,
        overwrite: bool = False,
    ) -> None:
        """
        Export the surface mesh to a GIFTI surface file.

        Writes the vertex coordinates and triangular faces as a GIFTI
        (``.surf.gii``) file, the surface format used by Connectome Workbench,
        HCP and fMRIPrep.

        Parameters
        ----------
        filename : str
            Output filename, should end with .gii (e.g., ``lh.pial.surf.gii``).

        save_annotation : str, optional
            Path to save associated annotation file in FreeSurfer format.

        map_name : str, optional
            Name of parcellation/overlay to export alongside the geometry.

        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename is invalid or file exists and overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Notes
        -----
        Only the geometry is stored in the GIFTI file. When the hemisphere is
        'lh' or 'rh', it is recorded in the ``AnatomicalStructurePrimary``
        metadata as ``CortexLeft`` or ``CortexRight``.

        Examples
        --------
        >>> surface.export_to_gifti("lh.pial.surf.gii")
        >>> surface.export_to_gifti("lh.pial.surf.gii", save_annotation="lh.aparc.annot", map_name="aparc")
        """

        # Validate filename
        if not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if not filename:
            raise ValueError("filename cannot be empty")

        # Check if the filename exists as a valid path
        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Ensure the directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        # If save_annotation is provided, save the annotation data
        if save_annotation is not None:
            self.export_annotation(
                filename=save_annotation, parc_name=map_name, overwrite=overwrite
            )

        structures = {"lh": "CortexLeft", "rh": "CortexRight"}
        meta = (
            {"AnatomicalStructurePrimary": structures[self.hemi]}
            if self.hemi in structures
            else {}
        )

        pointset = nib.gifti.GiftiDataArray(
            np.asarray(self.mesh.points, dtype=np.float32),
            intent="NIFTI_INTENT_POINTSET",
            datatype="float32",
        )
        triangles = nib.gifti.GiftiDataArray(
            np.asarray(self.mesh.regular_faces, dtype=np.int32),
            intent="NIFTI_INTENT_TRIANGLE",
            datatype="int32",
        )
        gii = nib.gifti.GiftiImage(
            darrays=[pointset, triangles],
            meta=nib.gifti.GiftiMetaData.from_dict(meta),
        )
        nib.save(gii, filename)

        print(f"Surface exported to {filename}")

    ##############################################################################################
    def export_to_pyvista(
        self,
        filename: str,
        save_annotation: str = None,
        map_name: str = None,
        overwrite: bool = False,
    ) -> None:
        """
        Export surface to VTK, STL, or PLY format using PyVista.

        Saves the surface mesh in formats supported by PyVista, preserving
        geometry and optionally scalar data or colors. The file format is
        determined by the filename extension.

        Parameters
        ----------
        filename : str
            Output filename with extension (.vtk, .ply, or .stl).

        save_annotation : str, optional
            Path to save annotation file in FreeSurfer format.

        map_name : str, optional
            Name of overlay to include as scalar data or vertex colors.

        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename is invalid, map_name not found, or file exists and
            overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Notes
        -----
        VTK format can store additional scalar data and colors. PLY and STL
        formats primarily store geometry. When map_name is specified, the
        overlay data is prepared as vertex colors using associated colortables.

        Examples
        --------
        >>> surface.export_to_pyvista("brain.vtk")
        >>> surface.export_to_pyvista("surface.ply", map_name="thickness")
        """

        # Validate filename
        if not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if not filename:
            raise ValueError("filename cannot be empty")

        # Check if the filename exists as a valid path
        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Ensure the directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        # If save_annotation is provided, save the annotation data
        if save_annotation is not None:
            self.export_annotation(
                filename=save_annotation, parc_name=map_name, overwrite=overwrite
            )

        if map_name is not None:
            # Ensure the map_name is valid
            if not isinstance(map_name, str):
                raise ValueError("map_name must be a string")
            if not map_name:
                raise ValueError("map_name cannot be empty")

            # Ensure the map_name exists in the mesh point data
            if map_name not in self.mesh.point_data:
                raise ValueError(f"Map '{map_name}' not found in mesh point data")

            # Set the active scalars to the specified map_name
            self.mesh.set_active_scalars(map_name)

            # Prepare colors
            self.prepare_colors(
                overlay_name=map_name,
                cmap=None,  # Use the colortable for this map
                vmin=None,
                vmax=None,
                range_min=None,
                range_max=None,
                range_color=(128, 128, 128, 255),
            )

            # Save the mesh (no texture parameter needed for vertices colors)
            self.mesh.save(filename)

        else:
            # Use PyVista's built-in save method for VTK format
            self.mesh.save(filename)

    ##############################################################################################
    def export_to_freesurfer(
        self,
        filename: str,
        save_annotation: str = None,
        map_name: str = None,
        overwrite: bool = False,
    ) -> None:
        """
        Export surface to FreeSurfer binary format.

        Saves the surface mesh in FreeSurfer's native binary geometry format,
        which efficiently stores vertex coordinates and triangular face
        connectivity for neuroimaging applications.

        Parameters
        ----------
        filename : str
            Output filename, typically without extension (e.g., 'lh.pial').
        save_annotation : str, optional
            Path to save annotation file containing parcellation data.
        map_name : str, optional
            Name of parcellation to export with the annotation file.
        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename is invalid or file exists and overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Notes
        -----
        FreeSurfer format is a compact binary representation optimized for
        neuroimaging workflows. The format stores only geometry data;
        additional data like parcellations are saved separately as .annot files.

        FreeSurfer tools read the coordinates as tkregister RAS of the volume stored
        in :attr:`volume_info`, which is kept from the loaded file. If the vertices
        were moved to scanner RAS with :meth:`apply_cras`, move them back with
        ``apply_cras(..., inverse=True)`` before exporting.

        Examples
        --------
        >>> surface.export_to_freesurfer("lh.pial")
        >>> surface.export_to_freesurfer("rh.white", save_annotation="rh.aparc.annot", map_name="aparc")
        """

        if not isinstance(filename, str):
            raise ValueError("filename must be a string")
        if not filename:
            raise ValueError("filename cannot be empty")

        # Check if the filename exist as a valid path
        if os.path.exists(filename) and not overwrite:
            raise ValueError(
                f"File '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Ensure the directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        # If save_annotation is provided, save the annotation data
        if save_annotation is not None:
            self.export_annotation(
                filename=save_annotation, parc_name=map_name, overwrite=overwrite
            )

        # Separating vertices and faces
        vertices = self.mesh.points
        faces = self.mesh.regular_faces

        # Use nibabel to write FreeSurfer geometry, with the volume geometry of the
        # source file so FreeSurfer tools place the surface in scanner space
        nib.freesurfer.write_geometry(
            filename, vertices, faces, volume_info=self.volume_info or ()
        )

    ##############################################################################################
    def map_to_annotation(
        self, map_name: str, annot_id: str = None
    ) -> cltfree.AnnotParcellation:
        """
        Convert a map with a colortable into an AnnotParcellation object.

        The vertex-wise values of the map become the region codes of the
        annotation, and its colortable gives the region colors and names.

        Parameters
        ----------
        map_name : str
            Name of the map to convert. It must have an entry in
            ``self.colortables``.

        annot_id : str, optional
            ID of the annotation. If None, the map name is used.

        Returns
        -------
        AnnotParcellation
            The parcellation, independent of this surface: changing one does not
            change the other. Its colors are between 0 and 255, as for an
            annotation read from a file, and regions of the colortable that no
            vertex belongs to are left out. The opacity of the surface colortable
            is not kept: the fourth column of the annotation colortable is the
            FreeSurfer transparency, set to 0.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded.

        ValueError
            If the map does not exist, if it has no colortable, if it is not a
            vertex-wise map of integer values, or if none of its values belongs to
            the colortable.

        See Also
        --------
        load_annotation : Attach an AnnotParcellation to a surface.
        export_annotation : Write a map with a colortable to a .annot file.

        Examples
        --------
        >>> from clabtoolkit.freesurfertools import AnnotParcellation
        >>> surf = Surface.simulate_surface('icosphere', nsub=4, seed=0)
        >>> parc = AnnotParcellation.simulate_annotation(surf, n_regions=3, seed=0)
        >>> surf.load_annotation(parc, 'simulated')
        >>> annot = surf.map_to_annotation('simulated')
        >>> annot.regnames
        ['auto-roi-001', 'auto-roi-002', 'auto-roi-003']
        >>> annot.save_annotation('/tmp/lh.simulated.annot')  # doctest: +SKIP
        """

        if not self.is_loaded():
            raise RuntimeError("No surface data loaded. Load data first.")

        if not isinstance(map_name, str) or not map_name:
            raise ValueError("map_name must be a non-empty string")

        if map_name not in self.mesh.point_data:
            raise ValueError(
                f"Map '{map_name}' not found in mesh point data. "
                f"Available maps: {sorted(self.mesh.point_data.keys())}"
            )

        if map_name not in self.colortables:
            raise ValueError(
                f"Map '{map_name}' has no colortable. Only maps with a colortable "
                "(parcellations) can be converted to an annotation"
            )

        ctable_info = self.colortables[map_name]

        # The fourth column is the opacity of the surface colortable, while in
        # FreeSurfer it is the transparency, 0 in most annotations.
        # load_annotation reads that 0 back as fully opaque.
        regtable = np.array(ctable_info["color_table"], dtype=np.float64)
        regtable[:, 3] = 0

        # The AnnotParcellation copies the values, the colortable and the names
        annot_obj = cltfree.AnnotParcellation(
            codes=np.asarray(self.mesh.point_data[map_name]),
            regtable=regtable,
            regnames=ctable_info["names"],
            annot_id=map_name if annot_id is None else annot_id,
            hemi=self.hemi,
        )

        return annot_obj

    ###############################################################################################
    def export_annotation(
        self,
        filename: str,
        parc_name: str,
        overwrite: bool = False,
    ) -> None:
        """
        Export parcellation data to a FreeSurfer annotation file.

        Saves vertex-wise parcellation labels, associated color lookup table,
        and region names in FreeSurfer's .annot format for use with FreeSurfer
        tools and visualization software.

        Parameters
        ----------
        filename : str
            Output filename for annotation file (should end with .annot).

        parc_name : str
            Name of parcellation overlay to export from the surface data.

        overwrite : bool, default False
            Whether to overwrite existing files.

        Raises
        ------
        ValueError
            If filename or parc_name is invalid, parcellation not found, or
            file exists and overwrite is False.
        FileNotFoundError
            If the output directory does not exist.

        Notes
        -----
        Requires the parcellation to have an associated colortable with region
        names and colors. The annotation format preserves the mapping between
        vertex labels, region names, and visualization colors.

        Examples
        --------
        >>> surface.export_annotation("lh.aparc.annot", "aparc")
        >>> surface.export_annotation("rh.destrieux.annot", "destrieux", overwrite=True)
        """

        # If save_annotation is provided, save the annotation data
        if not isinstance(filename, str):
            raise ValueError("The annotation filename must be a string")

        if not filename:
            raise ValueError("The annotation filename cannot be empty")

        # Check if the annotation file exists
        if os.path.isfile(filename) and not overwrite:
            raise ValueError(
                f"Annotation file '{filename}' already exists. Please set overwrite to True or choose a different name."
            )

        # Check if the directory exists
        annot_directory = os.path.dirname(filename)
        if annot_directory and not os.path.exists(annot_directory):
            raise FileNotFoundError(f"Directory '{annot_directory}' does not exist")

        if not isinstance(parc_name, str):
            raise ValueError("parc_name must be a string")
        if not parc_name:
            raise ValueError("parc_name cannot be empty")

        # Ensure the parc_name exists in the mesh point data
        if parc_name not in self.mesh.point_data:
            raise ValueError(f"Map '{parc_name}' not found in mesh point data")

        # If there is a colortable for this map, save it in FreeSurfer format.
        # map_to_annotation works on copies, so the colortable of this surface is
        # never modified.
        if parc_name in self.colortables:
            annot_obj = self.map_to_annotation(parc_name)
            annot_obj.save_annotation(filename, overwrite=overwrite)
        else:
            print(
                f"Warning: No colortable found for map '{parc_name}'. Annotation file will not be saved."
            )

    ###############################################################################################
    def apply_cras(
        self,
        cras: str | Path | np.ndarray | tuple | list,
        source: bool = True,
        inverse: bool = False,
    ) -> "Surface":
        """
        Apply the CRAS (Center of the Rotation in Anatomical Space) offset to the
        surface mesh.

        FreeSurfer surfaces are stored in surface RAS (tkrRAS) coordinates, whose
        origin is the center of the conformed volume. Adding the CRAS offset moves the
        vertices into the scanner RAS space of the original volume, which is required
        before mapping a volume onto the surface with :meth:`map_volume_to_surface`.

        Parameters
        ----------
        cras : str, Path, np.ndarray, tuple or list
            CRAS transformation to apply. It can be:

            - str or Path: path to a FreeSurfer ``.lta`` file (e.g.
              ``mri/transforms/talairach.lta``) from which the coordinates are read.
            - tuple, list or np.ndarray of 3 values: the (x, y, z) offset itself.
            - np.ndarray of shape (4, 4): a full affine transformation.

        source : bool, default True
            Only used when ``cras`` is a file path. If True the source volume CRAS is
            used, otherwise the destination volume CRAS.

        inverse : bool, default False
            If True, apply the inverse transformation, moving the vertices from
            scanner RAS back to surface RAS.

        Returns
        -------
        Surface
            The surface itself, so the call can be chained.

        Raises
        ------
        ValueError
            If the mesh is empty, if the ``.lta`` file does not exist or contains no
            CRAS entry, or if the transformation is neither 3 coordinates nor a 4x4
            matrix.

        Notes
        -----
        This method modifies the mesh points in place.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> surface.apply_cras('/opt/freesurfer/subjects/bert/mri/transforms/talairach.lta')
        >>> print(surface.mesh.points[:5])  # Check transformed coordinates

        >>> # Passing the coordinates directly, then undoing the shift
        >>> surface.apply_cras((5.3, 18.2, -7.1))
        >>> surface.apply_cras((5.3, 18.2, -7.1), inverse=True)
        """

        if self.mesh is None or self.mesh.n_points == 0:
            raise ValueError("Mesh is empty or not defined.")

        # Read the coordinates from the .lta file when a path is supplied
        if isinstance(cras, (str, Path)):
            lta_file = str(cras)

            if not os.path.exists(lta_file):
                raise ValueError(f"CRAS file not found: {lta_file}")

            cras = cltfree.get_cras_coordinates(lta_file, source=source)
            if cras is None:
                raise ValueError(
                    f"No {'src' if source else 'dst'} CRAS entry found in {lta_file}"
                )

        # get_cras_coordinates returns a tuple, so cast it to an array for the arithmetic
        cras = np.asarray(cras, dtype=float)

        if cras.size == 3:
            # A CRAS offset is a pure translation
            offset = cras.ravel()
            if inverse:
                offset = -offset

            self.mesh.points = self.mesh.points + offset

        elif cras.shape == (4, 4):
            if inverse:
                cras = np.linalg.inv(cras)

            ones = np.ones((self.mesh.n_points, 1))
            points_homogeneous = np.hstack([self.mesh.points, ones])
            self.mesh.points = (cras @ points_homogeneous.T).T[:, :3]

        else:
            raise ValueError(
                "Invalid CRAS transformation provided. It must contain 3 coordinates "
                f"or be a 4x4 matrix, got shape {cras.shape}."
            )

        return self

    ###############################################################################################
    def apply_affine(
        self, affine: np.ndarray, inverse: bool = False, inplace: bool = True
    ) -> Union["Surface", np.ndarray]:
        """
        Apply an affine transformation to the surface mesh.

        Parameters
        ----------
        affine : np.ndarray
            A 4x4 affine transformation matrix.

        inverse : bool, default False
            If True, apply the inverse of the affine transformation.

        inplace : bool, default True
            If True, modifies the current object. If False it leaves the surface
            untouched and returns the transformed coordinates.

        Returns
        -------
        Surface or np.ndarray
            If inplace=True, returns the surface object with the transformed mesh.
            If inplace=False, returns the transformed coordinates with shape
            (n_points, 3), leaving the surface untouched.

        Raises
        ------
        ValueError
            If the mesh is empty or if the affine is not a 4x4 matrix.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> surface.apply_affine(affine_matrix)
        >>> print(surface.mesh.points[:5])  # Check transformed coordinates

        >>> # Keeping the surface untouched
        >>> moved = surface.apply_affine(affine_matrix, inplace=False)
        >>> print(moved[:5])  # Transformed coordinates
        """

        if self.mesh is None or self.mesh.n_points == 0:
            raise ValueError("Mesh is empty or not defined.")

        if affine.shape != (4, 4):
            raise ValueError(
                f"Invalid affine transformation provided. It must be a 4x4 matrix, got shape {affine.shape}."
            )

        if inverse:
            affine = np.linalg.inv(affine)

        ones = np.ones((self.mesh.n_points, 1))
        points_homogeneous = np.hstack([self.mesh.points, ones])
        transformed_points = (affine @ points_homogeneous.T).T[:, :3]

        # Return the transformed coordinates either in place or as a new array
        if not inplace:
            return transformed_points

        self.mesh.points = transformed_points

        return self

    ###############################################################################################
    def get_bounding_box(self) -> np.ndarray:
        """
        Get the axis-aligned bounding box of the surface mesh.

        Returns
        -------
        np.ndarray
            A 2x3 array where the first row contains the minimum x, y, z
            coordinates and the second row contains the maximum x, y, z
            coordinates.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded, or if the mesh has no points.

        See Also
        --------
        simulate_image : Simulate a volume covering this bounding box.

        Examples
        --------
        >>> surface = Surface('lh.pial')
        >>> bbox = surface.get_bounding_box()
        >>> print(bbox)
        [[-70. -70. -70.]
         [ 70.  70.  70.]]
        >>>
        >>> # Extent and centre of the surface
        >>> extent = bbox[1] - bbox[0]
        >>> centre = bbox.mean(axis=0)
        """

        if not self.is_loaded() or self.mesh.n_points == 0:
            raise RuntimeError("No surface data loaded. Load data first.")

        return np.vstack([self.mesh.points.min(axis=0), self.mesh.points.max(axis=0)])

    ###############################################################################################
    def simulate_image(
        self,
        simulated_image: str = None,
        voxel_size: float | tuple[float, float, float] = 1.0,
        padding: float = 5.0,
        mask: str = "interior",
        n_volumes: int = None,
        distribution: str = "normal",
        random_seed: int = None,
        **dist_params,
    ) -> "nib.Nifti1Image":
        """
        Simulate a NIfTI volume covering the bounding box of the surface.

        Builds a voxel grid from :meth:`get_bounding_box`, derives a mask from it,
        and hands that mask to :func:`clabtoolkit.imagetools.simulate_image`, which
        fills the masked voxels with random values. The result is a volume that is
        spatially registered with the surface, which is useful to test and
        demonstrate any surface-to-volume or volume-to-surface code without needing
        a real subject.

        Parameters
        ----------
        simulated_image : str, optional
            Output file path, ending in '.nii' or '.nii.gz'. If None, a temporary
            file name is generated.

        voxel_size : float or tuple of 3 floats, default 1.0
            Size of the voxels in millimetres, isotropic when a single value is
            given.

        padding : float, default 5.0
            Margin in millimetres added around the bounding box on every side, so
            the surface is not flush against the edge of the volume.

        mask : {'interior', 'box'}, default 'interior'
            Which voxels receive random values. 'interior' keeps only the voxels
            enclosed by the surface, giving a volume shaped like the surface, while
            'box' fills the whole bounding box.

        n_volumes : int, optional
            Number of volumes in the output, forwarded to
            :func:`clabtoolkit.imagetools.simulate_image`. Defaults to 3 there, and
            1 produces a purely 3D image.

        distribution : {'normal', 'uniform', 'exponential'}, default 'normal'
            Statistical distribution used for the random values.

        random_seed : int, optional
            Seed for reproducible values.

        **dist_params : dict
            Distribution parameters forwarded unchanged: ``loc`` and ``scale`` for
            'normal', ``low`` and ``high`` for 'uniform', ``scale`` for
            'exponential'.

        Returns
        -------
        nibabel.Nifti1Image
            The simulated volume, also written to ``simulated_image``.

        Raises
        ------
        RuntimeError
            If no surface data has been loaded, if the installed PyVista is too old
            to provide ``voxelize_binary_mask`` (added in PyVista 0.45), or if the
            interior mask comes out empty.

        ValueError
            If ``voxel_size``, ``padding`` or ``mask`` are invalid.

        See Also
        --------
        get_bounding_box : Axis-aligned bounding box used to build the grid.
        simulate_surface : Create a simulated surface.
        map_volume_to_surface : Sample a volume onto this surface.

        Notes
        -----
        The grid is axis aligned, and its affine is the diagonal matrix of the
        voxel sizes translated to the padded corner of the bounding box, so voxel
        centres coincide with the grid PyVista voxelizes into and the volume lands
        exactly on the surface in world coordinates.

        The 'interior' mask relies on ``vtkPolyDataToImageStencil`` through PyVista
        and assumes a closed surface. A warning is issued when the surface has open
        edges, since the result is then only as good as the algorithm's attempt to
        close the contours slice by slice.

        Examples
        --------
        >>> surf = Surface.simulate_surface('icosphere', radius=40, nsub=5, maps=None)
        >>>
        >>> # 3D volume shaped like the surface
        >>> img = surf.simulate_image('/tmp/sim.nii.gz', n_volumes=1, random_seed=0)
        >>> img.shape
        (91, 91, 91)
        >>>
        >>> # 4D volume filling the whole bounding box, uniform values
        >>> img = surf.simulate_image(
        ...     '/tmp/sim4d.nii.gz', mask='box', n_volumes=10,
        ...     distribution='uniform', low=0, high=100,
        ... )
        >>>
        >>> # Coarser grid with a wider margin
        >>> img = surf.simulate_image('/tmp/sim2mm.nii.gz', voxel_size=2.0, padding=10.0)
        """

        # Imported here, and not at the top of the module, to keep the import
        # graph of surfacetools free of the image processing stack
        from . import imagetools as cltimage

        if not self.is_loaded() or self.mesh.n_points == 0:
            raise RuntimeError("No surface data loaded. Load data first.")

        if mask not in ("interior", "box"):
            raise ValueError(f"mask must be 'interior' or 'box', got '{mask}'")

        spacing = np.atleast_1d(np.asarray(voxel_size, dtype=np.float64)).ravel()
        if spacing.size == 1:
            spacing = np.repeat(spacing, 3)
        elif spacing.size != 3:
            raise ValueError(
                "voxel_size must be a scalar or a sequence of three values, got "
                f"{spacing.size} values"
            )

        if np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
            raise ValueError(
                f"voxel_size values must be finite and positive, got {voxel_size}"
            )

        padding = float(padding)
        if padding < 0 or not np.isfinite(padding):
            raise ValueError(f"padding must be finite and non-negative, got {padding}")

        # ------------------------------------------------------------------ #
        # Build the voxel grid from the bounding box of the surface
        # ------------------------------------------------------------------ #
        bounding_box = self.get_bounding_box()

        origin = bounding_box[0] - padding
        extent = (bounding_box[1] + padding) - origin
        dimensions = np.ceil(extent / spacing).astype(int) + 1

        if np.prod(dimensions.astype(np.float64)) > 512**3:
            warnings.warn(
                f"The requested grid has {np.prod(dimensions)} voxels "
                f"({tuple(dimensions)}). Consider a larger voxel_size.",
                stacklevel=2,
            )

        # The NIfTI affine maps voxel indices to world coordinates exactly the way
        # PyVista places its grid points, so both stay aligned
        affine = np.eye(4)
        affine[:3, :3] = np.diag(spacing)
        affine[:3, 3] = origin

        # ------------------------------------------------------------------ #
        # Derive the mask
        # ------------------------------------------------------------------ #
        if mask == "box":
            mask_data = np.ones(tuple(dimensions), dtype=np.uint8)

        else:
            if not hasattr(self.mesh, "voxelize_binary_mask"):
                raise RuntimeError(
                    "mask='interior' requires PyVista 0.45 or newer, which "
                    "provides PolyData.voxelize_binary_mask. Use mask='box' "
                    "instead, or upgrade PyVista."
                )

            if self.mesh.n_open_edges > 0:
                warnings.warn(
                    f"The surface has {self.mesh.n_open_edges} open edges. The "
                    "interior mask assumes a closed surface, so the result may be "
                    "inaccurate. Use mask='box' to avoid the voxelization.",
                    stacklevel=2,
                )

            reference_volume = pv.ImageData(
                dimensions=tuple(int(value) for value in dimensions),
                spacing=tuple(spacing),
                origin=tuple(origin),
            )

            voxelized = self.mesh.voxelize_binary_mask(
                reference_volume=reference_volume
            )

            # PyVista stores the mask as point data in Fortran order
            mask_data = np.asarray(voxelized.point_data["mask"]).reshape(
                voxelized.dimensions, order="F"
            )

            if not np.any(mask_data):
                raise RuntimeError(
                    "The interior mask is empty: no voxel of the grid lies inside "
                    "the surface. This usually means the surface is not closed, or "
                    "that it is too thin for the requested voxel_size. Use "
                    "mask='box', a smaller voxel_size, or a closed surface."
                )

        # ------------------------------------------------------------------ #
        # Let imagetools fill the masked voxels with random values
        # ------------------------------------------------------------------ #
        reference = nib.Nifti1Image(mask_data.astype(np.float32), affine)

        # n_volumes is only forwarded when it was set, so that the default of
        # imagetools.simulate_image applies in both the versions that accept None
        # and the ones that expect a positive integer
        if n_volumes is not None:
            dist_params["n_volumes"] = n_volumes

        return cltimage.simulate_image(
            reference,
            simulated_image=simulated_image,
            distribution=distribution,
            random_seed=random_seed,
            **dist_params,
        )

    ###############################################################################################
    def plot(
        self,
        maps: str | list[str] = None,
        cmap: str | list[str] = "viridis",
        vmin: np.float64 = None,
        vmax: np.float64 = None,
        range_min: np.float64 = None,
        range_max: np.float64 = None,
        range_color: tuple = (128, 128, 128, 255),
        use_opacity: bool = False,
        views: str | list[str] = None,
        views_orientation: str = "grid",
        hemi: str = "lh",
        notebook: bool = False,
        smooth: bool = False,
        smooth_iterations: int = 20,
        show_edges: bool = False,
        edge_color: tuple = (0, 0, 0, 255),
        line_width: float = 0.5,
        show_colorbar: bool = None,
        colorbar_title: str | list[str] = None,
        colorbar_position: str = "bottom",
        opacity: float | list[float] = 1.0,
        save_path: str = None,
        config: str | Path | dict = None,
    ):
        """
        Plot the surface with specified overlay and visualization parameters.

        Renders the surface mesh with optional overlays using PyVista, supporting
        multiple camera views, custom colormaps, and interactive or static output.
        Handles both categorical parcellation data and continuous scalar overlays.

        Parameters
        ----------
        maps : str | list[str], default "default"
            Name of the maps to visualize from the surface's point data.

        cmap : str, optional
            Colormap for scalar data. If None, uses parcellation colors for
            categorical data or 'viridis' for scalar data.

        vmin : float, optional
            Minimum value for colormap scaling. If None, uses data minimum.

        vmax : float, optional
            Maximum value for colormap scaling. If None, uses data maximum.

        range_min : float, optional
            Minimum data value to include in the visualization. Values below
            this threshold will be displayed in range_color.

        range_max : float, optional
            Maximum data value to include in the visualization. Values above
            this threshold will be displayed in range_color.

        range_color : Tuple, default (128, 128, 128, 255)
            RGBA color for values outside the specified data range.

        use_opacity : bool, default False
            Whether to apply opacity based on data values.

        views : str or List[str], default ["lateral"]
            Camera view(s): 'lateral', 'medial', 'dorsal', 'ventral', 'anterior',
            'posterior', or multiple views like ['lateral', 'medial']. Also supports
            preset layouts: '4_views', '6_views', '8_views' with optional orientation.

        hemi : str, default "lh"
            Hemisphere to visualize: 'lh' (left) or 'rh' (right).

        notebook : bool, default False
            Whether to display in Jupyter notebook. If False, opens interactive window.

        show_colorbar : bool, optional
            Whether to display the colorbar. If None (default) it is determined
            automatically: it is hidden for overlays coloured with a colortable
            and shown otherwise.

        colorbar_title : str, optional
            Title for the colorbar. Uses overlay name if None.

        colorbar_position : str, default "bottom"
            Colorbar position: 'bottom', 'top', 'left', or 'right'.

        save_path : str, optional
            Path to save plot as image. If None, displays interactively.

        config : str, Path or dict, optional
            Visualization configuration. Can be a path to a JSON file or a dictionary.
            If None, the default configuration is loaded.

        Returns
        -------
        Plotter
            PyVista plotter object for further customization.

        Raises
        ------
        ValueError
            If overlay not found or invalid view parameter.

        Examples
        --------
        >>> surface.plot(maps="aparc")
        >>> surface.plot(maps="thickness", cmap="hot", views="medial", show_colorbar=True)
        """

        # If the smooth_iterations parameter is not an integer, convert it to int
        if not isinstance(smooth_iterations, int):
            smooth_iterations = int(smooth_iterations)
        if not isinstance(line_width, float):
            line_width = float(line_width)

        # self.prepare_colors(maps=overlay_name, cmap=cmap, vmin=vmin, vmax=vmax)
        from . import visualization_utils as visutils

        # loading the configuration if None
        if config is None:
            # Loading the default configuration file
            cwd = os.path.dirname(os.path.abspath(__file__))

            # Default to the standard configuration file
            def_config_file = os.path.join(cwd, "config", "viz_views.json")
            config = visutils.load_configs(def_config_file)

        # Detect if the radius is different from the configuration and update if necessary
        def_smooth = config["objs_conf"]["surface"]["smooth"]
        def_smooth_iterations = config["objs_conf"]["surface"]["smooth_iterations"]
        def_show_edges = config["objs_conf"]["surface"]["show_edges"]
        def_line_width = config["objs_conf"]["surface"]["line_width"]
        def_edge_color = cltcol.harmonize_colors(
            config["objs_conf"]["surface"]["edge_color"], output_format="hex"
        )[0]
        edge_color = cltcol.harmonize_colors(edge_color, output_format="hex")[0]

        if def_smooth != smooth:
            config["objs_conf"]["surface"]["smooth"] = smooth

        if def_smooth_iterations != smooth_iterations:
            config["objs_conf"]["surface"]["smooth_iterations"] = smooth_iterations

        if def_show_edges != show_edges:
            config["objs_conf"]["surface"]["show_edges"] = show_edges

        if def_edge_color.lower() != edge_color.lower():
            config["objs_conf"]["surface"]["edge_color"] = edge_color

        if def_line_width != line_width:
            config["objs_conf"]["surface"]["line_width"] = line_width

        if config["objs_conf"]["surface"]["smooth"]:
            pass

        # self.prepare_colors(overlay_name=maps, cmap=cmap, vmin=vmin, vmax=vmax)

        if views is None:
            views = ["lateral"]
        if maps is None:
            maps = self.active_scalar

        # Only decide for the user when the flag was not supplied
        if show_colorbar is None:
            dict_ctables = self.colortables
            show_colorbar = not (cmap is None and maps in dict_ctables)

        from . import visualizationtools as cltvis

        plotter = cltvis.BrainPlotter()

        plotter.plot(
            self,
            hemi_id=hemi,
            views=views,
            views_orientation=views_orientation,
            map_names=maps,
            colormaps=cmap,
            v_limits=(vmin, vmax),
            use_opacity=use_opacity,
            range_color=range_color,
            v_range=(range_min, range_max),
            notebook=notebook,
            colorbar=show_colorbar,
            colorbar_titles=colorbar_title,
            colorbar_position=colorbar_position,
            save_path=save_path,
            config_file=config,
        )

    #################################################################################################
    def smooth(
        self,
        smooth_iterations: int = 10,
        pass_band: float = 0.1,
        inplace: bool = True,
    ) -> "Surface | None":
        """
        Apply Taubin smoothing to the surface mesh.

        Parameters
        ----------
        smooth_iterations : int, default 10
            Number of smoothing iterations.

        pass_band : float, default 0.1
            Pass band of the windowed-sinc filter. Lower values give stronger smoothing.

        inplace : bool, default True
            If True, smooth this surface and return None.
            If False, leave this surface unchanged and return a smoothed copy.

        Returns
        -------
        Surface or None
            The smoothed copy if ``inplace=False``, otherwise None.

        Examples
        --------
        >>> surf.smooth(smooth_iterations=20)                     # modifies surf
        >>> smoothed = surf.smooth(smooth_iterations=20, inplace=False)  # surf unchanged
        """
        if smooth_iterations < 1:
            raise ValueError("smooth_iterations must be a positive integer.")

        target = self if inplace else copy.deepcopy(self)
        target.mesh = target.mesh.smooth_taubin(
            n_iter=smooth_iterations, pass_band=pass_band
        )

        return None if inplace else target

    ###############################################################################################
    def clip(
        self,
        at: tuple[float, float, float] | np.ndarray,
        remove: str,
        inplace: bool = False,
    ) -> "Surface | None":
        """
        Cut away the part of the surface lying beyond a point, along one to three axes.

        The removed part is given by letters, relative to ``at``: ``"S"`` removes
        everything above ``at`` (z > at[2]), ``"LAS"`` removes the corner that is at
        the same time left of, anterior to and above ``at`` (an octant), ``"AS"`` the
        anterior-superior wedge. Used for cutaway figures, with the slices of
        :meth:`Volume.cutaway <clabtoolkit.volumetools.Volume.cutaway>`.

        Parameters
        ----------
        at : tuple of 3 floats or np.ndarray
            Point (mm) through which the cutting planes pass, in the space of the
            surface. Only its coordinates along the axes named in ``remove`` are used.
        remove : str
            One to three letters among R/L (x), A/P (y) and S/I (z), case-insensitive,
            at most one per axis. Each letter removes the side of its plane in that
            direction: R the side where x > at[0], L where x < at[0], and so on.
        inplace : bool, default False
            If False, leave this surface unchanged and return a cut copy. If True, cut
            this surface and return None.

        Returns
        -------
        Surface or None
            The cut copy if ``inplace=False``, otherwise None. Its maps and color tables
            are kept. It is an open surface (the cut is not capped).

        Raises
        ------
        ValueError
            If ``remove`` is not valid or ``at`` does not have 3 values.

        Examples
        --------
        >>> top_removed = surf.clip(at=(0, 0, 20), remove="S")
        >>> notched = surf.clip(at=(0, 10, 20), remove="LAS")   # surf unchanged
        """
        mesh = self.mesh
        box = cut_box(at, remove, mesh.bounds)

        target = self if inplace else copy.deepcopy(self)
        # invert=True keeps what lies outside the box
        clipped = mesh.clip_box(box, invert=True).extract_surface(algorithm=None)
        clipped.point_data.pop("vtkOriginalPointIds", None)

        # The clip interpolates the maps on the new vertices along the cut: right for
        # continuous maps, wrong for labels (between labels 1 and 9 it invents 2 or 8).
        # Integer maps take the value of the nearest original vertex instead.
        int_maps = [
            name
            for name in clipped.point_data.keys()
            if name in mesh.point_data.keys()
            and np.asarray(mesh.point_data[name]).dtype.kind in "iub"
        ]
        if int_maps and clipped.n_points:
            _, nearest = cKDTree(mesh.points).query(clipped.points)
            for name in int_maps:
                clipped.point_data[name] = np.asarray(mesh.point_data[name])[nearest]

        target.mesh = clipped
        return None if inplace else target


#################################################################################################
# Letters of the removed part of a cut: axis and side (+1: beyond ``at``, -1: before it)
_CUT_LETTERS = {
    "R": (0, 1),
    "L": (0, -1),
    "A": (1, 1),
    "P": (1, -1),
    "S": (2, 1),
    "I": (2, -1),
}


def parse_remove(remove: str) -> dict[int, int]:
    """
    Read the letters naming the part removed by a cut.

    Parameters
    ----------
    remove : str
        One to three letters among R/L (x), A/P (y) and S/I (z), case-insensitive,
        at most one per axis, e.g. ``"S"``, ``"AS"`` or ``"LAS"``.

    Returns
    -------
    dict
        ``{axis: side}``: for each cut axis (0 = x, 1 = y, 2 = z), +1 when the side
        where the coordinate is greater than the cut is removed (R, A, S), -1 otherwise.

    Raises
    ------
    ValueError
        If ``remove`` is empty, has an unknown letter, or two letters on one axis.

    Examples
    --------
    >>> parse_remove("LAS")
    {0: -1, 1: 1, 2: 1}
    """
    if not isinstance(remove, str) or not remove.strip():
        raise ValueError(
            "remove must be 1 to 3 letters among R/L, A/P and S/I, e.g. 'S' or 'LAS'."
        )
    sides: dict[int, int] = {}
    for letter in remove.strip().upper():
        if letter not in _CUT_LETTERS:
            raise ValueError(
                f"Unknown letter {letter!r} in remove={remove!r}: use R/L, A/P and S/I."
            )
        axis, side = _CUT_LETTERS[letter]
        if axis in sides:
            raise ValueError(
                f"remove={remove!r} has two letters on the same axis: give at most one "
                "of R/L, one of A/P and one of S/I."
            )
        sides[axis] = side
    return sides


def cut_box(
    at: tuple[float, float, float] | np.ndarray,
    remove: str,
    bounds: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """
    Box of the part removed by a cut, as ``(xmin, xmax, ymin, ymax, zmin, zmax)``.

    Along each axis named in ``remove``, the box goes from ``at`` to the edge of
    ``bounds`` on the removed side; along the other axes it covers ``bounds``. The box
    is padded by a margin beyond ``bounds`` so that nothing at the edge is kept by
    rounding. One letter gives a half space, two a wedge, three an octant.

    Parameters
    ----------
    at : tuple of 3 floats or np.ndarray
        Point (mm) through which the cutting planes pass.
    remove : str
        Letters of the removed part (see :func:`parse_remove`).
    bounds : tuple of 6 floats
        ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of the object being cut.

    Returns
    -------
    tuple of 6 floats
        The removed box.

    Examples
    --------
    >>> cut_box((0, 10, 20), "S", (-50, 50, -60, 60, -40, 70))
    (-51.2, 51.2, -61.2, 61.2, 20.0, 71.2)
    """
    at = np.asarray(at, dtype=float).ravel()
    if at.size != 3:
        raise ValueError("at must be a point with 3 coordinates (x, y, z) in mm.")
    sides = parse_remove(remove)
    lo = np.asarray(bounds[0::2], dtype=float)
    hi = np.asarray(bounds[1::2], dtype=float)
    margin = max(float((hi - lo).max()) * 0.01, 1.0)
    box_lo, box_hi = lo - margin, hi + margin
    for axis, side in sides.items():
        # a cut beyond the object gives an empty box (nothing removed) or the whole
        # object, never an inverted box
        cut = min(max(at[axis], box_lo[axis]), box_hi[axis])
        if side > 0:
            box_lo[axis] = cut
        else:
            box_hi[axis] = cut
    return tuple(
        float(v)
        for v in (box_lo[0], box_hi[0], box_lo[1], box_hi[1], box_lo[2], box_hi[2])
    )


#################################################################################################
def merge_surfaces(
    surfaces: list[str | Path | Surface],
    color_table: dict = None,
    map_name: str = "surf_id",
) -> Surface | None:
    """
    Merge multiple surface meshes into a single surface with distinct region IDs.
    Combines multiple surface meshes into one, assigning unique IDs to each
    surface region for parcellation and visualization.

    Parameters
    ----------

    surfaces : List[Union[str, Path, Surface]]
        List of surface meshes to merge. Each item can be:

        - Surface object
        - File path (str or Path) to a surface file

    color_table : dict, optional
        Colortable dictionary defining names and colors for each surface.
        If None, a default colortable with distinguishable colors is created.

        The dictionary should have the following structure::

            {
                "names": List[str],  # List of surface names
                "color_table": np.ndarray,  # Nx5 array of RGBA colors and IDs
                "lookup_table": None  # Placeholder for future use
            }

    map_name : str, default "surf_id"
        Name of the overlay map to store surface IDs in the merged surface.

    Returns
    -------
    Union[Surface, None]
        Merged Surface object with distinct region IDs, or None if merging fails.

    Raises
    ------
    TypeError
        If surfaces is not a list or contains invalid items.
    ValueError
        If color_table is invalid or does not match number of surfaces.
    Examples
    --------
    Merge multiple surface files with a custom colortable:
    >>> surfaces = ["lh.pial", "rh.pial", "lh.white", "rh.white"]
    >>> color_table = {
    ...     "names": ["Left Pial", "Right Pial", "Left White", "Right White"],
    ...     "color_table": np.array([[255, 0, 0, 255, 1],
    ...                              [0, 255, 0, 255, 2],
    ...                              [0, 0, 255, 255, 3],
    ...                              [255, 255, 0, 255, 4]])
    ... }
    >>> merged_surface = merge_surfaces(surfaces, color_table=color_table, map_name="region_id")
    >>> print(merged_surface)
    Merged Surface with 4 regions and distinct IDs.


    """

    if not isinstance(surfaces, list):
        raise TypeError("surface_list must be a list")

    if any(not isinstance(surf, (str, Path, Surface)) for surf in surfaces):
        raise TypeError(
            "All items in surface_list must be Surface objects, file paths, or Path objects"
        )

    if not surfaces:
        return None

    if len(surfaces) == 1:
        if isinstance(surfaces[0], Surface):
            return surfaces[0]
        else:
            return Surface(surfaces[0])

    n_surfaces = len(surfaces)

    # Validate color_table if provided
    if color_table is not None:
        if not isinstance(color_table, dict):
            raise TypeError("color_table must be a dictionary")

        required_keys = ["names", "color_table"]
        if not all(key in color_table for key in required_keys):
            raise ValueError(f"color_table must contain the keys: {required_keys}")

        if len(color_table["names"]) != n_surfaces:
            raise ValueError(
                "Length of 'names' in color_table must match number of surfaces"
            )
        if color_table["color_table"].shape[0] != n_surfaces:
            raise ValueError(
                "Number of rows in 'color_table' must match number of surfaces"
            )
        color_table_dict = color_table
        color_table_array = color_table["color_table"]
    else:
        # Create default color table
        colors = cltcol.create_distinguishable_colors(n_surfaces)
        color_table_array = cltcol.colors_to_table(
            colors=colors, alpha_values=1, values=range(n_surfaces)
        )
        color_table_array[:, :3] = color_table_array[:, :3] / 255
        color_table_array[:, 4] = np.arange(n_surfaces) + 1
        surface_names = [f"mesh_{i}" for i in range(n_surfaces)]
        color_table_dict = {
            "names": surface_names,
            "color_table": color_table_array,
            "lookup_table": None,
        }

    # Tag the points of every surface with its ID before merging. The merge
    # removes duplicated points, so point counts cannot be used to find
    # which surface each merged point comes from.
    tagged = []
    for i, surf in enumerate(surfaces):
        try:
            surf_copy = (
                copy.deepcopy(surf) if isinstance(surf, Surface) else Surface(surf)
            )
        except Exception as e:
            print(f"Merge failed: {e}")
            return None
        surf_copy.mesh.point_data[map_name] = np.full(
            surf_copy.mesh.n_points, color_table_array[i, 4], dtype=float
        )
        tagged.append(surf_copy)

    try:
        merged = tagged[0].add_surface(tagged[1:])
    except Exception as e:
        print(f"Merge failed: {e}")
        return None

    merged.colortables[map_name] = color_table_dict

    return merged


################################################################################################
def create_surface_colortable(
    colors: str | list[str] | np.ndarray,
    struct_names: list[str] = None,
    alpha: float = 1.0,
) -> dict:
    """
    Create a colortable dictionary used for surface parcellation and visualization.
    Generates a colortable mapping region names and colors for surface parcellations.


    Parameters
    ----------
    colors : str, List[str], or np.ndarray
        Colors for each region. Can be:

        - String: Single color name or hex code (applied to all regions)
        - List of strings: Color names or hex codes for each region
        - numpy.ndarray: Nx3 or Nx4 array of RGB(A) values (0-255)

    struct_names : List[str], optional
        List of region names corresponding to colors. If None, generic names
        like 'region_1', 'region_2', etc. are assigned.
        Length must match number of colors if provided.

    alpha : float, default 1.0
        Alpha transparency for colors (0.0 to 1.0). Applied uniformly if colors
        do not include alpha channel.

    Returns
    -------
    dict
        Dictionary with keys:

        - 'struct_names': List of region names
        - 'color_table': Nx4 numpy array of RGBA colors (0-255)
        - 'lookup_table': None (placeholder for future use)

    Raises
    ------
    ValueError
        If alpha is out of range or struct_names length does not match colors.

    Examples
    --------
    Create a colortable with specified colors and names:

    >>> colors = array([[255,   0,   0, 204],
    ...                 [  0, 255,   0, 204],
    ...                 [  0,   0, 255, 204]])
    >>> names = ['Region A', 'Region B', 'Region C']
    >>> colortable = create_surface_colortable(colors, struct_names=names, alpha=0.8)
    >>> print(colortable)
    {'struct_names': ['Region A', 'Region B', 'Region C'],
    'color_table': array([[255,   0,   0, 204],
                        [  0, 255,   0, 204],
                        [  0,   0, 255, 204]]),
    'lookup_table': None}

    """

    # Validate alpha value
    if isinstance(alpha, int):
        alpha = float(alpha)

    # If the alpha is not in the range [0, 1], raise an error
    if not (0 <= alpha <= 1):
        raise ValueError(f"Alpha value must be in the range [0, 1], got {alpha}")

    # Handle color input
    colors = cltcol.harmonize_colors(colors, output_format="rgb")

    tmp_ctable = cltcol.colors_to_table(colors=colors, alpha_values=alpha)
    tmp_ctable[:, :3] = tmp_ctable[:, :3] / 255  # Ensure colors are between 0 and 1

    if struct_names is None:
        struct_names = [f"region_{i+1}" for i in range(tmp_ctable.shape[0])]

    elif len(struct_names) != tmp_ctable.shape[0]:
        raise ValueError(
            "Length of struct_names must match number of colors in the colortable"
        )

    # Store parcellation information in organized structure
    colortable = {
        "names": struct_names,
        "color_table": tmp_ctable,
        "lookup_table": None,  # Will be populated by _create_parcellation_colortable if needed
    }

    return colortable
