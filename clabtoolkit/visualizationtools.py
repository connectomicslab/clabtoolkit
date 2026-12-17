"""The visualizationtools module provides publication-quality brain surface visualization
with flexible layout configurations and advanced rendering capabilities.

It also has an interactive orthogonal viewer (axial, coronal, sagittal and 3D) for
volumetric images and parcellations: the ``OrthoViewer`` class and ``plot_volume``.
"""

from __future__ import annotations

# Standard library imports
import copy
import os
import warnings
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib

# Third-party imports
import numpy as np
import pyvista as pv
import vtk
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.transforms import blended_transform_factory
from nibabel.processing import resample_from_to

# Use TYPE_CHECKING to avoid circular imports
# Importing local modules
# Note: The following imports are placed here to avoid circular import issues. If you need to use these modules
from . import build_visualization_layout as vislayout
from . import colorstools as cltcol
from . import misctools as cltmisc
from . import parcellationtools as cltparc
from . import pointstools as cltpts
from . import surfacetools as cltsurf
from . import tracttools as clttract
from . import visualization_utils as visutils
from . import volumetools as cltvol


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############            Section 1: Class dedicated to plot Surface objects              ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class BrainPlotter:
    """
    A comprehensive brain surface visualization tool using PyVista.

    This class provides flexible brain plotting capabilities with multiple view configurations,
    customizable colormaps, and optional colorbar support for neuroimaging data visualization.

    Attributes
    ----------
    config_file : str
        Path to the JSON configuration file containing layout definitions.

    figure_conf : dict
        Loaded figure configuration with styling settings.

    views_conf : dict
        Loaded views configuration with layout definitions.

    Examples
    --------
    >>> plotter = BrainPlotter("brain_plot_configs.json")
    >>> plotter.plot_hemispheres(surf_lh, surf_rh, map_name="thickness",
    ...                          views="8_views", colorbar=True)
    >>>
    >>> # Dynamic view selection
    >>> plotter.plot_hemispheres(surf_lh, surf_rh, views=["lateral", "medial", "dorsal"])
    """

    ###############################################################################################
    def __init__(self, config_file: str | Path | dict = None):
        """
        Initialize the BrainPlotter with configuration file.

        Parameters
        ----------
        config_file : str, optional
            Path to JSON file containing figure and view configurations.
            If None, uses default "viz_views.json" from config directory.

        Raises
        ------
        FileNotFoundError
            If the configuration file doesn't exist.

        ValueError
            If the configuration file does not contain valid JSON.

        KeyError
            If required keys 'figure_conf' or 'views_conf' are missing.

        Examples
        --------
        >>> plotter = BrainPlotter()  # Use default config
        >>>
        >>> plotter = BrainPlotter("custom_views.json")  # Use custom config
        """

        # Loading the default configuration file
        cwd = os.path.dirname(os.path.abspath(__file__))

        # Default to the standard configuration file
        def_config_file = os.path.join(cwd, "config", "viz_views.json")
        configs = visutils.load_configs(def_config_file)
        self.config_file = def_config_file

        if config_file is not None:
            # Use the provided configuration file path
            try:
                if isinstance(config_file, dict):
                    user_configs = copy.deepcopy(config_file)

                elif isinstance(config_file, str) or isinstance(config_file, Path):
                    user_configs = cltmisc.load_json(config_file)
                    self.config_file = config_file

                else:
                    raise TypeError("config_file must be a str, Path, or Dict")

                # Update default configs with user configs
                configs = cltmisc.update_dict(configs, user_configs)

            except Exception as e:
                print(f"Error loading configuration file: {e}")

        # Create attributes
        config_keys = list(configs.keys())
        for key in config_keys:
            setattr(self, key, configs[key])

        # Define mapping from simple view names to configuration titles
        self._view_name_mapping = {
            "lateral": ["LH: Lateral view", "RH: Lateral view"],
            "medial": ["LH: Medial view", "RH: Medial view"],
            "dorsal": ["Dorsal view"],
            "ventral": ["Ventral view"],
            "rostral": ["Rostral view"],
            "caudal": ["Caudal view"],
        }

    ################################################################################################
    def _update_configs(self, config_file: str | Path | dict):
        """
        Update the plotting configurations from a new configuration file.

        Parameters
        ----------
        config_file : str, Path, Dict
            Path to the new JSON configuration file or a dictionary with configurations.
        """

        # Load new configurations
        if isinstance(config_file, dict):
            configs = copy.deepcopy(config_file)

        else:
            configs = cltmisc.load_json(config_file)

        # Create attributes
        config_keys = list(configs.keys())
        for key in config_keys:
            if key in self.__dict__:
                tmp = getattr(self, key)
                upd_dict = cltmisc.update_dict(
                    tmp, configs[key], merge_lists=True, allow_new_keys=True
                )
                setattr(
                    self,
                    key,
                    upd_dict,
                )

            else:
                print(
                    f"Warning: Key '{key}' not found in existing attributes. Skipping update."
                )

    ###############################################################################################
    def _build_plotting_config(
        self,
        views: list,
        hemi_id: str | list[str] = None,
        orientation: str = "horizontal",
        objs2plot: Any | list[Any] = None,
        maps_dict: dict = None,
        colorbar: bool = True,
        colorbar_style: str = "individual",
        colorbar_position: str = "right",
    ):
        """
        Build the plotting configuration based on user inputs.

        Returns
        -------
        Tuple[List[int], List[float], List[float], List[Tuple], Dict, List[Dict]]
            (shape, row_weights, col_weights, groups, brain_positions, colorbar_positions)
        """

        # Normalize inputs
        hemi_id = ["lh", "rh"] if hemi_id is None else hemi_id
        maps_dict = {} if maps_dict is None else maps_dict
        objs2plot = cltmisc.to_list(objs2plot) if objs2plot else []
        maps_names = list(maps_dict.keys())
        n_maps = len(maps_names)
        n_objs = len(objs2plot)

        # Force single view when both maps and objs2plot > 1
        if n_maps > 1 and n_objs > 1 and len(views) > 1:
            print(
                "🔧 FORCING single view (dorsal) because n_maps > 1, n_objects > 1 and n_views > 1"
            )
            views = ["dorsal"]

        # Get view configuration
        view_ids = visutils.get_views_to_plot(self, views, hemi_id=hemi_id)
        n_views = len(view_ids)

        if n_maps > 1 and n_objs > 1:
            view_ids = ["merg-dorsal"]
            n_views = 1

        print(
            f"Number of views: {n_views}, Number of maps: {n_maps}, Number of objects: {n_objs}"
        )

        # Check if colorbar is needed
        # colorbar = colorbar and visutils.colorbar_needed(maps_names, surfaces)

        # Build configuration based on dimensions
        config, colorbar_list = vislayout.build_layout_config(
            self,
            view_ids,
            objs2plot,
            maps_dict,
            colorbar,
            orientation,
            colorbar_style,
            colorbar_position,
        )

        return (
            view_ids,
            config,
            colorbar_list,
        )

    ###############################################################################################
    @staticmethod
    def _prepare_rgba(
        rgba: np.ndarray, use_opacity: bool = True, opacity: float = None
    ) -> np.ndarray:
        """
        Adjust the alpha channel of an RGBA array before adding it to the plotter.

        Parameters
        ----------
        rgba : np.ndarray
            RGB or RGBA colors with shape (n_points, 3) or (n_points, 4).

        use_opacity : bool, default True
            If False, the alpha channel is removed and the colors are fully opaque.

        opacity : float, optional
            Constant opacity, between 0 and 1, replacing the alpha channel. If None,
            the alpha channel of the input is kept unchanged.

        Returns
        -------
        np.ndarray
            The colors with the alpha channel removed, kept or replaced.
        """

        rgba = np.asarray(rgba)

        if not use_opacity:
            return rgba[:, :3]

        if opacity is None:
            return rgba

        # Replace the alpha channel by the requested constant opacity, respecting
        # whether the colors are stored in the 0-1 or in the 0-255 range
        rgb = rgba[:, :3]
        scale = 255.0 if rgb.size and rgb.max() > 1.0 else 1.0
        alpha = np.full((rgb.shape[0], 1), opacity * scale)

        return np.column_stack([rgb, alpha]).astype(rgba.dtype, copy=False)

    ###############################################################################################
    def _add_object_to_plotter(
        self,
        plotter: pv.Plotter,
        obj: (
            cltsurf.Surface
            | clttract.Tractogram
            | cltpts.PointsCloud
            | cltvol.ImageSlice
        ),
        use_opacity: bool = True,
        opacity: float = None,
    ) -> None:
        """
        Add a single object to the current subplot of a PyVista plotter.

        This method centralizes the rendering of the different object types so that
        all the plotting methods of the class behave in the same way.

        Parameters
        ----------
        plotter : pv.Plotter
            Plotter instance. The target subplot must be selected beforehand.

        obj : Surface, Tractogram, PointsCloud or ImageSlice
            Object to render. It must already contain its "rgba" colors.

        use_opacity : bool, default True
            If False, the alpha channel is discarded and the object is fully opaque.

        opacity : float, optional
            Constant opacity, between 0 and 1, applied to the whole object. If None,
            the alpha channel already stored in the object is used.

        Raises
        ------
        TypeError
            If the object is not a Surface, Tractogram, PointsCloud or ImageSlice.
        """

        # Common appearance settings shared by all the object types
        mesh_kwargs = {
            "ambient": self.figure_conf["mesh_ambient"],
            "diffuse": self.figure_conf["mesh_diffuse"],
            "specular": self.figure_conf["mesh_specular"],
            "specular_power": self.figure_conf["mesh_specular_power"],
            "smooth_shading": self.figure_conf["mesh_smooth_shading"],
            "show_scalar_bar": False,
        }

        if isinstance(obj, clttract.Tractogram):
            tracts = obj.tracts
            all_points = np.vstack(tracts)
            all_rgba = self._prepare_rgba(
                np.vstack(obj.data_per_point["rgba"]), use_opacity, opacity
            )

            # Build the lines connectivity array
            # Format: [n1, idx0, idx1, ..., n2, idx0, idx1, ...]
            lines = []
            offset = 0
            for tract in tracts:
                n = len(tract)
                lines.append(n)
                lines.extend(range(offset, offset + n))
                offset += n

            # Create a single PolyData with all the curves
            poly = pv.PolyData()
            poly.points = all_points
            poly.lines = np.array(lines, dtype=np.int_)
            poly.point_data["rgba"] = all_rgba

            if self.objs_conf["tracts"]["tubes"]:
                # The tube filter propagates the point data to the generated tubes
                poly = poly.tube(
                    radius=self.objs_conf["tracts"]["tube_radius"],
                    n_sides=self.objs_conf["tracts"]["tube_sides"],
                )
                plotter.add_mesh(poly, scalars="rgba", rgb=True, **mesh_kwargs)

            else:
                plotter.add_mesh(
                    poly, scalars="rgba", line_width=2, rgb=True, **mesh_kwargs
                )

        elif isinstance(obj, cltpts.PointsCloud):
            rgba_data = self._prepare_rgba(obj.point_data["rgba"], use_opacity, opacity)

            plotter.add_points(
                obj.coords,
                render_points_as_spheres=self.objs_conf["points"]["spheres"],
                point_size=self.objs_conf["points"]["spheres_radius"],
                scalars=rgba_data,
                rgb=True,
                **mesh_kwargs,
            )

        elif isinstance(obj, cltsurf.Surface):
            # Work on a copy so the colors of the supplied object are not modified
            mesh = copy.deepcopy(obj.mesh)
            if "rgba" in mesh.point_data:
                mesh.point_data["rgba"] = self._prepare_rgba(
                    mesh.point_data["rgba"], use_opacity, opacity
                )
            if self.objs_conf["surface"]["smooth"]:
                smooth_iterations = self.objs_conf["surface"]["smooth_iterations"]
                mesh = mesh.smooth_taubin(n_iter=smooth_iterations, pass_band=0.1)

            edge_color_rgb = cltcol.harmonize_colors(
                self.objs_conf["surface"]["edge_color"], output_format="rgb"
            )
            edge_color_rgb = tuple(np.asarray(edge_color_rgb).ravel().tolist())

            plotter.add_mesh(
                mesh,
                scalars="rgba",
                show_edges=self.objs_conf["surface"]["show_edges"],
                edge_color=edge_color_rgb,
                line_width=self.objs_conf["surface"]["line_width"],
                rgb=True,
                **mesh_kwargs,
            )

        elif isinstance(obj, cltvol.ImageSlice):
            if obj.is_empty:  # nothing left of the plane (e.g. outside the mask)
                return
            mesh = obj.mesh.copy()
            mesh.point_data["rgba"] = self._prepare_rgba(
                mesh.point_data["rgba"], use_opacity, opacity
            )
            # No lighting: the gray levels of an image must not change with the angle
            plotter.add_mesh(
                mesh, scalars="rgba", rgb=True, lighting=False, show_scalar_bar=False
            )

            # Outlines as tubes: the plane cuts them in half, so they show from either
            # side of the slice, and their size (mm) follows the figure when printed
            slices_conf = self.objs_conf.get("slices", {})
            radius_scale = slices_conf.get("outline_radius_scale", 0.25)
            n_sides = slices_conf.get("outline_tube_sides", 12)
            for outline in obj.outlines.values():
                lines = outline["mesh"]
                if lines.n_points == 0:
                    continue
                tube = lines.tube(
                    radius=outline["width"] * radius_scale, n_sides=n_sides
                )
                plotter.add_mesh(
                    tube,
                    color=outline["color"],
                    opacity=1.0 if opacity is None or not use_opacity else opacity,
                    smooth_shading=True,
                    show_scalar_bar=False,
                )

        else:
            raise TypeError(
                "Objects to plot must be Surface, Tractogram, PointsCloud or ImageSlice "
                f"instances, got {type(obj).__name__}."
            )

    ###############################################################################################
    def _set_subplot_camera(self, plotter: pv.Plotter, view_id: str) -> None:
        """
        Apply the camera parameters of a given view to the current subplot.

        Parameters
        ----------
        plotter : pv.Plotter
            Plotter instance. The target subplot must be selected beforehand.

        view_id : str
            Identifier of the view, as defined in the views configuration. Merged
            views ("merg-*") reuse the camera of their left hemisphere equivalent.
        """

        # Replace merg from the view id if needed
        if "merg" in view_id:
            view_id = view_id.replace("merg", "lh")

        camera_params = self.views_conf[view_id]
        plotter.camera_position = camera_params["view"]
        plotter.camera.azimuth = camera_params["azimuth"]
        plotter.camera.elevation = camera_params["elevation"]
        plotter.camera.zoom(camera_params["zoom"])

    ###############################################################################################
    @staticmethod
    def _build_subplot_title(view_id: str) -> str:
        """
        Build the title of a subplot from its view identifier.

        Parameters
        ----------
        view_id : str
            Identifier of the view, usually formatted as "<hemisphere>-<view>".

        Returns
        -------
        str
            Title of the subplot. View identifiers that do not follow the expected
            format are capitalized and returned as they are.
        """

        if "-" not in view_id:
            return view_id.capitalize()

        view_name = view_id.split("-")[1].capitalize()

        if "lh" in view_id:
            return f"Left hemisphere: {view_name} view"

        elif "rh" in view_id:
            return f"Right hemisphere: {view_name} view"

        return f"{view_name} view"

    ###############################################################################################
    @staticmethod
    def _parse_scene_views(views: Any) -> tuple[list[str], list[dict]]:
        """
        Split the views of a scene into view names and views given as a direction.

        Parameters
        ----------
        views : str, sequence of 3 numbers, dict or list of them
            See ``views`` in :meth:`plot_scene`.

        Returns
        -------
        names : list of str
            The named views (view names or layout names), in their order.
        directions : list of dict
            The direction views, in their order, as ``{"direction", "up", "zoom",
            "title"}`` with unit vectors.

        Raises
        ------
        ValueError
            If a direction view is not valid.
        """

        def is_direction(item) -> bool:
            if isinstance(item, (str, dict)):
                return False
            try:
                arr = np.asarray(item, dtype=float)
            except (TypeError, ValueError):
                return False
            return arr.shape == (3,)

        def unit(vector, what: str) -> np.ndarray:
            try:
                arr = np.asarray(vector, dtype=float).ravel()
            except (TypeError, ValueError):
                arr = np.array([])
            if arr.size != 3 or not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"The {what} of a view must be 3 numbers (x, y, z), got {vector!r}."
                )
            norm = np.linalg.norm(arr)
            if norm == 0:
                raise ValueError(f"The {what} of a view cannot be zero.")
            return arr / norm

        def parse_direction(item) -> dict:
            settings = item if isinstance(item, dict) else {"direction": item}
            unknown = set(settings) - {"direction", "up", "zoom", "title"}
            if unknown:
                raise ValueError(
                    f"Unknown keys {sorted(unknown)} in a view: use 'direction', 'up', "
                    "'zoom' and 'title'."
                )
            if "direction" not in settings:
                raise ValueError("A view given as a dict needs a 'direction'.")
            direction = unit(settings["direction"], "direction")
            if settings.get("up") is not None:
                up = unit(settings["up"], "up direction")
            elif abs(direction[2]) > 0.999:
                up = np.array([0.0, 1.0, 0.0])  # seen from above or below: anterior up
            else:
                up = np.array([0.0, 0.0, 1.0])
            if np.linalg.norm(np.cross(direction, up)) < 1e-6:
                raise ValueError(
                    "The up direction of a view cannot be parallel to its direction."
                )
            zoom = float(settings.get("zoom", 1.0))
            if zoom <= 0:
                raise ValueError(f"The zoom of a view must be positive, got {zoom}.")
            return {
                "direction": direction,
                "up": up,
                "zoom": zoom,
                "title": str(settings.get("title", "") or ""),
            }

        if isinstance(views, (str, dict)) or is_direction(views):
            items = [views]
        elif isinstance(views, (list, tuple)):
            items = list(views)
        else:
            raise ValueError(
                "views must be a view name, a direction (dx, dy, dz), a dict with a "
                "'direction', or a list of them."
            )

        names, directions = [], []
        for item in items:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) or is_direction(item):
                directions.append(parse_direction(item))
            else:
                raise ValueError(
                    f"Invalid view {item!r}: give a view name, a direction (dx, dy, dz) "
                    "or a dict with a 'direction'."
                )
        return names, directions

    ###############################################################################################
    @staticmethod
    def _set_direction_camera(plotter: pv.Plotter, settings: dict) -> None:
        """
        Look at the objects of the current subplot from a direction.

        Parameters
        ----------
        plotter : pv.Plotter
            Plotter instance. The target subplot must be selected and its objects added.
        settings : dict
            A direction view from :meth:`_parse_scene_views`: the camera is placed
            along ``direction`` from the center of the objects, with ``up`` upward,
            then fitted to the objects and zoomed by ``zoom``.
        """
        bounds = np.asarray(plotter.renderer.bounds, dtype=float)
        lo, hi = bounds[0::2], bounds[1::2]
        focal = (lo + hi) / 2
        distance = max(float(np.linalg.norm(hi - lo)), 1.0)
        plotter.camera_position = [
            tuple(focal + settings["direction"] * distance),
            tuple(focal),
            tuple(settings["up"]),
        ]
        plotter.reset_camera()  # fits the objects, keeps the direction
        plotter.camera.zoom(settings["zoom"])

    ###############################################################################################
    def _remove_duplicated_views(self, view_ids: list[str]) -> list[str]:
        """
        Remove the view identifiers that share the same camera parameters.

        Single view names, such as "dorsal", are expanded by the views configuration
        into one identifier per hemisphere ("lh-dorsal" and "rh-dorsal"). Some of
        those pairs, the dorsal and the ventral ones, define exactly the same camera.
        Methods rendering all the objects on every view must keep only one of them to
        avoid producing identical subplots.

        Parameters
        ----------
        view_ids : List[str]
            View identifiers, as returned by the views configuration.

        Returns
        -------
        List[str]
            The view identifiers whose cameras are different, in their original order.
        """

        unique_views = []
        seen_cameras = []

        for view_id in view_ids:
            camera = self.views_conf[view_id.replace("merg", "lh")]

            if camera not in seen_cameras:
                seen_cameras.append(camera)
                unique_views.append(view_id)

        return unique_views

    ###############################################################################################
    @staticmethod
    def _build_scene_titles(view_ids: list[str]) -> list[str]:
        """
        Build the subplot titles of a scene.

        A scene contains all its objects on every view, so the titles refer to the
        camera and not to a hemisphere. The side is only mentioned when the same view
        is shown from both sides, as happens with the lateral or the medial views.

        Parameters
        ----------
        view_ids : List[str]
            View identifiers of the scene.

        Returns
        -------
        List[str]
            One title per view identifier.
        """

        view_names = [
            view_id.split("-")[1] if "-" in view_id else view_id for view_id in view_ids
        ]

        titles = []
        for view_id, view_name in zip(view_ids, view_names, strict=False):
            # Only disambiguate the sides when the same view appears more than once
            if view_names.count(view_name) > 1:
                side = {"lh": "Left ", "rh": "Right "}.get(view_id.split("-")[0], "")
            else:
                side = ""

            if side:
                titles.append(f"{side}{view_name.lower()} view")
            else:
                titles.append(f"{view_name.capitalize()} view")

        return titles

    ###############################################################################################
    def _add_colorbars(self, plotter: pv.Plotter, colorbar_list: list[dict]) -> None:
        """
        Add the colorbars to their corresponding subplots.

        Parameters
        ----------
        plotter : pv.Plotter
            Plotter instance where the colorbars will be added.

        colorbar_list : List[Dict]
            Colorbar descriptions. Entries equal to False are skipped, as well as
            the ones belonging to categorical maps, for which no colorbar is
            currently implemented.
        """

        for colorbar_dict in colorbar_list or []:
            if colorbar_dict is False:
                continue

            row, col = colorbar_dict["position"]
            plotter.subplot(row, col)

            if colorbar_dict["colormap"] == "colortable":
                continue  # Currently, no colorbar for categorical maps is implemented

            visutils.add_colorbar(
                self,
                plotter=plotter,
                colorbar_subplot=(row, col),
                vmin=colorbar_dict["vmin"],
                vmax=colorbar_dict["vmax"],
                map_name=colorbar_dict["map_name"],
                colormap=colorbar_dict["colormap"],
                colorbar_title=colorbar_dict["title"],
                colorbar_position=colorbar_dict["orientation"],
            )

    ###############################################################################
    def plot(
        self,
        objs2plot: cltsurf.Surface | clttract.Tractogram | cltpts.PointsCloud | list,
        hemi_id: str | list[str] = "lh",
        views: str | list[str] = "dorsal",
        views_orientation: str = "horizontal",
        notebook: bool = False,
        map_names: str | list[str] = None,
        v_limits: tuple[float, float] | list[tuple[float, float]] | None = (
            None,
            None,
        ),
        v_range: tuple[float, float] | list[tuple[float, float]] | None = (
            None,
            None,
        ),
        range_color: tuple = (128, 128, 128, 255),
        use_opacity: bool = True,
        colormaps: str | list[str] = "BrBG",
        save_path: str | None = None,
        non_blocking: bool = False,
        colorbar: bool = True,
        colorbar_style: str = "individual",
        colorbar_titles: str | list[str] = None,
        colorbar_position: str = "right",
        config_file: str | Path | dict = None,
        window_size: tuple[int, int] | None = None,
    ) -> None:
        """
        Plot brain surfaces with optional threading and screenshot support.

        Parameters
        ----------
        objs2plot : Union[cltsurf.Surface, clttract.Tractogram, cltpts.PointsCloud, List]
            Object(s) to plot. Can be a single object or a list of objects.

        hemi_id : List[str], default ["lh"]
            Hemisphere identifiers.

        views : Union[str, List[str]], default "dorsal"
            View angles for the surfaces.

        views_orientation : str, default "horizontal"
            Orientation of the views layout.

        notebook : bool, default False
            Whether running in Jupyter notebook environment.

        map_names : Union[str, List[str]], optional
            Names of the surface maps to plot. Defaults to ["default"].

        v_limits : Optional[Union[Tuple[float, float], List[Tuple[float, float]]]], default (None, None)
            Value limits for colormapping.

        v_range : Optional[Union[Tuple[float, float], List[Tuple[float, float]]]], default (None, None)
            Value range for colormap application. Values outside this range will be displayed in range_color.

        range_color : Tuple, default (128, 128, 128, 255)
            RGBA color to use for values outside the specified v_range.

        colormaps : Union[str, List[str]], default "BrBG"
            Colormaps to use for each map.

        use_opacity : bool, default True
            Whether to use opacity in the surface rendering. This is important when saving to HTML format to
            ensure proper visualization. If False, surfaces will be fully opaque.

        save_path : Optional[str], default None
            File path for saving the figure. If None, plot is displayed.

        non_blocking : bool, default False
            If True, display the plot in a separate thread, allowing the terminal
            or notebook to remain interactive. Only applies when save_path is None.

        colorbar : bool, default True
            Whether to show colorbars.

        colorbar_style : str, default "individual"
            Style of colormap application.

        colorbar_titles : Union[str, List[str]], optional
            Titles for the colorbars.

        colorbar_position : str, default "right"
            Position of the colorbars.

        config_file : str, Path or Dict, optional
            Path to a custom configuration file (JSON) or a dictionary containing
            configuration settings. If provided, it overrides the default settings.

        window_size : tuple of int, optional
            Size of the figure in pixels (width, height). If None, notebook
            figures use PyVista's default window size
            (``pv.global_theme.window_size``, 1024 x 768 by default) so they fit
            in the cell output, while windows and saved figures use the size of
            the current monitor.

        Returns
        -------
        None
            The function does not return any value. It either displays the plot or
            saves it to a file, depending on the parameters provided.

        """

        # Validate and process hemi_id parameter
        if isinstance(hemi_id, str):
            hemi_id = [hemi_id]

        # the hemi_id must be one of the following
        valid_hemi_ids = ["lh", "rh", "both"]

        # Leave in hemi_id only valid values
        hemi_id = [h for h in hemi_id if h in valid_hemi_ids]

        if "both" in hemi_id and len(hemi_id) > 1:
            hemi_id = ["lh", "rh"]

        # Loading custom configuration file if provided
        if config_file is not None:
            try:
                self._update_configs(config_file)

            except Exception as e:
                print(
                    f"Error loading configuration file: {e}. Using existing configurations."
                )

        # Preparing the surfaces to be plotted
        if not isinstance(objs2plot, list):
            obj2plot = [copy.deepcopy(objs2plot)]
        else:
            obj2plot = copy.deepcopy(objs2plot)

        # Filter to only available maps
        if map_names is None:
            map_names = ["default"]

        elif isinstance(map_names, str):
            map_names = [map_names]

        # Available overlays
        no_ctab_maps, map_names = visutils.find_common_map_names(obj2plot, map_names)

        # Preparing the maps dictionary
        maps_dict = {}
        no_ctab_maps_dict = {}
        if len(no_ctab_maps) != 0:
            no_ctab_maps_dict = visutils.prepare_map_plotting_params(
                no_ctab_maps,
                colormaps=colormaps,
                v_limits=v_limits,
                v_range=v_range,
                range_color=range_color,
                colorbar_titles=colorbar_titles,
            )

        # Difference list between map_names and no_ctab_maps
        diff_maps = list(set(map_names) - set(no_ctab_maps))
        ctab_maps_dict = {}
        if len(diff_maps) > 0:
            for map_name in diff_maps:
                ctab_maps_dict[map_name] = {
                    "colormap": "colortable",
                    "vmin": None,
                    "vmax": None,
                    "range_min": None,
                    "range_max": None,
                    "range_color": None,
                    "colorbar": False,
                    "colorbar_title": None,
                }
        # Merge both dictionaries
        maps_dict.update(ctab_maps_dict)
        maps_dict.update(no_ctab_maps_dict)

        # The layout indexes the maps by position, so they must follow map_names
        maps_dict = visutils.order_maps_dict(maps_dict, map_names)

        # Assing the name of the map for the colorbar titles if not provided
        for map_name in maps_dict.keys():
            if maps_dict[map_name]["colorbar_title"] is None:
                maps_dict[map_name]["colorbar_title"] = map_name

        (
            view_ids,
            config_dict,
            colorbar_dict_list,
        ) = self._build_plotting_config(
            views=views,
            objs2plot=obj2plot,
            maps_dict=maps_dict,
            colorbar=colorbar,
            orientation=views_orientation,
            hemi_id=hemi_id,
            colorbar_style=colorbar_style,
            colorbar_position=colorbar_position,
        )

        # Determine rendering mode based on save_path, environment, and threading preference
        save_mode, use_off_screen, use_notebook, use_threading = (
            visutils.determine_render_mode(save_path, notebook, non_blocking)
        )

        # Figure size: monitor size for windows and saved figures, smaller for notebooks
        window_size = visutils.resolve_window_size(window_size, use_notebook)

        # Create PyVista plotter with appropriate rendering mode
        plotter_kwargs = {
            "notebook": use_notebook,
            "window_size": window_size,
            "off_screen": use_off_screen,
            "shape": config_dict["shape"],
            "row_weights": config_dict["row_weights"],
            "col_weights": config_dict["col_weights"],
            "border": self.figure_conf.get("subplot_border", True),
        }

        groups = config_dict["groups"]
        if groups:
            plotter_kwargs["groups"] = groups

        pv_plotter = pv.Plotter(**plotter_kwargs)
        # Now you can place brain surfaces at specific positions
        pv_plotter.set_background(self.figure_conf["background_color"])

        brain_positions = config_dict["brain_positions"]

        # Computing the plot indexes
        subplot_indices = []
        n_subplots = len(pv_plotter.renderers)
        n_rows = config_dict["shape"][0]
        n_cols = config_dict["shape"][1]

        subplot_indices = []

        for _key, position in brain_positions.items():
            # Handle case where position might be a list/tuple of coordinates
            if isinstance(position, (list, tuple)) and len(position) >= 2:
                row, col = position[0], position[1]
            else:
                row, col = position

            # Ensure row and col are integers
            if isinstance(row, (list, tuple)):
                row = row[0] if row else 0

            if isinstance(col, (list, tuple)):
                col = col[0] if col else 0

            subplot_indices.append(int(row) * n_cols + int(col))

        # If there is any element of subplot_indices that is bigger than n_subplots do something else
        if any(sp_index > n_subplots for sp_index in subplot_indices):
            # Remove all the elements that are bigger than n_subplots

            # Take a vector from 0 to 6*4 and reshape it to a matrix of 6 rows and 4 columns and print it
            tmp = np.arange(0, n_rows * n_cols).reshape(n_rows, n_cols)
            # Now remove the last column and print the matrix
            tmp = tmp[:, :-1]

            # Now, if the matrix has n_rows bigger than 3, remove , from rows 3 to n_rows -1
            if tmp.shape[0] > 3:
                for cont, r in enumerate(range(1, tmp.shape[0])):
                    tmp[r, :] = tmp[r, :] - cont

            subplot_indices = tmp.T.flatten().tolist()

        map_limits = config_dict["colormap_limits"]
        for (map_idx, obj_idx, view_idx), (row, col) in brain_positions.items():
            pv_plotter.subplot(row, col)
            # Set background color from figure configuration
            pv_plotter.set_background(self.figure_conf["background_color"])
            tmp_view_name = view_ids[view_idx]

            # Split the view name if it contains '_'
            if "-" in tmp_view_name:
                tmp_view_name = tmp_view_name.split("-")[1]

                # Capitalize the first letter
                tmp_view_name = tmp_view_name.capitalize()

            pv_plotter.add_text(
                f"{map_names[map_idx]}, Object: {obj_idx}, View: {tmp_view_name}",
                font_size=self.figure_conf["title_font_size"],
                position="upper_edge",
                color=self.figure_conf["title_font_color"],
                shadow=self.figure_conf["title_shadow"],
                font=self.figure_conf["title_font_type"],
            )

            # Geting the vmin and vmax for the current map
            vmin, vmax, map_name = map_limits[map_idx, obj_idx, view_idx][0]

            # Select the colormap for the current map
            idx = [i for i, name in enumerate(map_names) if name == map_name]
            # colormap = colormaps[idx[0]] if idx else colormaps[0]

            colormap = maps_dict[map_names[idx[0]]]["colormap"]
            range_min = maps_dict[map_names[idx[0]]]["range_min"]
            range_max = maps_dict[map_names[idx[0]]]["range_max"]
            range_color = maps_dict[map_names[idx[0]]]["range_color"]

            # Add the brain surface mesh
            prep_obj = visutils.prepare_list_obj_for_plotting(
                obj2plot[obj_idx],
                map_names[map_idx],
                colormap,
                vmin=vmin,
                vmax=vmax,
                range_min=range_min,
                range_max=range_max,
                range_color=range_color,
            )
            for tmp_obj in prep_obj:
                self._add_object_to_plotter(pv_plotter, tmp_obj, use_opacity)

            # Set the camera view
            self._set_subplot_camera(pv_plotter, view_ids[view_idx])

        # And place colorbars at their positions
        self._add_colorbars(pv_plotter, colorbar_dict_list)

        # Linking the cameras from the subplots with the same view
        unique_v_indices = {key[2] for key in brain_positions.keys()}
        grouped_by_v_idx = {}

        for v_idx in unique_v_indices:
            grouped_by_v_idx[v_idx] = []
            for i, ((_m_idx, _s_idx, v_idx), (_row, _col)) in enumerate(
                brain_positions.items()
            ):
                if v_idx in grouped_by_v_idx:  # Safety check
                    grouped_by_v_idx[v_idx].append(subplot_indices[i])

        # After all subplots are created and populated, link the views
        for v_idx, positions in grouped_by_v_idx.items():
            if len(positions) > 1:
                # Link all views in this group
                try:
                    pv_plotter.link_views(positions)
                except Exception:
                    try:
                        # Try substracting 1 from positions bigger than n_horz_plots
                        # This is to handle the case when there are colorbars in the last column
                        # and there are more than 2 rows

                        # Get number of horizontal plots
                        n_horz_plots = pv_plotter.shape[1] - 1
                        # Substract 1 to all the elements in positions that are bigger than n_horz_plots
                        new_positions = np.arange(len(pv_plotter.renderers)).tolist()

                        # Remove the element equal to n_horz_plots-1 from new_positions
                        if n_horz_plots in new_positions:
                            new_positions.remove(n_horz_plots)

                        pv_plotter.link_views(new_positions)
                    except Exception:
                        print(
                            f"Could not link views for view index {v_idx} at positions {positions}"
                        )

        # Handle final rendering - either save, display blocking, or display non-blocking
        visutils.finalize_plot(pv_plotter, save_mode, save_path, use_threading)

    ###########################################################################
    def plot_hemispheres(
        self,
        obj_rh: cltsurf.Surface | clttract.Tractogram | cltpts.PointsCloud | list,
        obj_lh: cltsurf.Surface | clttract.Tractogram | cltpts.PointsCloud | list,
        map_name: str = "default",
        views: str | list[str] = "dorsal",
        vmin: float | None = None,
        vmax: float | None = None,
        range_min: float | None = None,
        range_max: float | None = None,
        range_color: tuple = (128, 128, 128, 255),
        use_opacity: bool = True,
        colormap: str = "viridis",
        colorbar: bool = True,
        colorbar_title: str = None,
        colorbar_position: str = "right",
        notebook: bool = False,
        non_blocking: bool = False,
        save_path: str | None = None,
        config_file: str | Path | dict = None,
        window_size: tuple[int, int] | None = None,
    ):
        """
        Plot brain hemispheres with multiple views.

        Parameters
        ----------
        obj_rh : Union[cltsurf.Surface, clttract.Tractogram, cltpts.PointsCloud]
            Right hemisphere object to plot. Can be a Surface, Tractogram, or PointsCloud.

        obj_lh : Union[cltsurf.Surface, clttract.Tractogram, cltpts.PointsCloud]
            Left hemisphere object to plot. Can be a Surface, Tractogram, or PointsCloud.

        map_name : str "default"
            Name of the data maps to visualize. Must be present in all the objects.

        views : str or list of str, default "dorsal"
            Views to display. Options include 'dorsal', 'ventral', 'lateral', 'medial', 'anterior', 'posterior'.
            Can be a single view or a list of views. It can also include different multiple views specified as layouts:
            >>> plotter = BrainPlotter("configs.json")
            >>> layouts = plotter.list_available_layouts()

        vmin : float, optional
            Minimum value for colormap scaling. If None, uses the minimum value from the data.

        vmax : float, optional
            Maximum value for colormap scaling. If None, uses the maximum value from the data.

        range_min : float, optional
            Minimum value for the value range. Values below this will be colored with `range_color`.

        range_max : float, optional
            Maximum value for the value range. Values above this will be colored with `range_color`.

        range_color : Tuple, default (128, 128, 128, 255)
            RGBA color to use for values outside the specified v_range.

        colormap : str, default "viridis"
            Colormap to use for visualization.

        colorbar : bool, default True
            Whether to display colorbars for the maps.

        colorbar_title : str, optional
            Title for the colorbar. If None, map name are used.

        colorbar_position : str, default "right"
            Position of the colorbars. Options are 'right' or 'bottom'.

        notebook : bool, default False
            Whether to render the plot in a Jupyter notebook environment.
            If True, uses notebook-compatible rendering.

        non_blocking : bool, default False
            If True, displays the plot in a non-blocking manner using threading.
            Only applicable when `notebook` is False and `save_path` is None.

        save_path : str, optional
            File path to save the rendered figure. If provided, the figure is saved to this path
            instead of being displayed.

        config_file : Union[str, Path, Dict], optional
            Path to a custom configuration file (JSON) or a dictionary containing configuration settings.
            If provided, this configuration will override the default settings for plotting.

        window_size : tuple of int, optional
            Size of the figure in pixels (width, height). If None, notebook
            figures use PyVista's default window size
            (``pv.global_theme.window_size``, 1024 x 768 by default) so they fit
            in the cell output, while windows and saved figures use the size of
            the current monitor.

        Returns
        -------
        None
            The function does not return any value. It either displays the plot or saves it to a
            file, depending on the parameters provided.

        """

        # Loading custom configuration file if provided
        if config_file is not None:
            try:
                self._update_configs(config_file)

            except Exception as e:
                print(
                    f"Error loading configuration file: {e}. Using existing configurations."
                )

        # Preparing the surfaces to be plotted
        if not isinstance(obj_lh, list):
            obj_lh = [copy.deepcopy(obj_lh)]

        if not isinstance(obj_rh, list):
            obj_rh = [copy.deepcopy(obj_rh)]

        # Filter to only available maps

        if isinstance(map_name, str):
            map_name = [map_name]

        all_objects = visutils.flatten_objects(obj_lh + obj_rh)

        # Available overlays
        no_ctab_map, map_name = visutils.find_common_map_names(all_objects, map_name)

        # Preparing the maps dictionary
        maps_dict = {}
        no_ctab_maps_dict = {}
        if len(no_ctab_map) != 0:
            no_ctab_maps_dict = visutils.prepare_map_plotting_params(
                no_ctab_map,
                colormaps=colormap,
                v_limits=(vmin, vmax),
                v_range=(range_min, range_max),
                range_color=range_color,
                colorbar_titles=colorbar_title,
            )

        # Difference list between map_names and no_ctab_maps
        diff_maps = list(set(map_name) - set(no_ctab_map))
        ctab_maps_dict = {}
        if len(diff_maps) > 0:
            for map_name in diff_maps:
                ctab_maps_dict[map_name] = {
                    "colormap": "colortable",
                    "vmin": None,
                    "vmax": None,
                    "range_min": None,
                    "range_max": None,
                    "range_color": None,
                    "colorbar": False,
                    "colorbar_title": None,
                }
        # Merge both dictionaries
        maps_dict.update(ctab_maps_dict)
        maps_dict.update(no_ctab_maps_dict)

        # Assing the name of the map for the colorbar titles if not provided
        for map_name in maps_dict.keys():
            if maps_dict[map_name]["colorbar_title"] is None:
                maps_dict[map_name]["colorbar_title"] = map_name

        valid_views = visutils.get_views_to_plot(self, views, ["lh", "rh"])

        n_views = len(valid_views)
        colorbar_size = self.figure_conf["colorbar_size"]

        limits_dict, charac_dict = visutils.get_map_characteristics(
            all_objects, maps_dict
        )

        ##### Determine colormap limits based on colorbar style #####
        colormap_limits = {}
        for view_idx in range(n_views):
            colormap_limits[(0, 0, view_idx)] = [limits_dict["shared"]]

        config_dict, colorbar_list = vislayout.grid_multi_views_layout(
            maps_dict,
            colormap_limits,
            charac_dict,
            valid_views,
            colorbar,
            colorbar_position,
            colorbar_size,
        )

        # Determine rendering mode based on save_path, environment, and threading preference
        save_mode, use_off_screen, use_notebook, use_threading = (
            visutils.determine_render_mode(save_path, notebook, non_blocking)
        )

        # Figure size: monitor size for windows and saved figures, smaller for notebooks
        window_size = visutils.resolve_window_size(window_size, use_notebook)

        # Create PyVista plotter with appropriate rendering mode
        plotter_kwargs = {
            "notebook": use_notebook,
            "window_size": window_size,
            "off_screen": use_off_screen,
            "shape": config_dict["shape"],
            "row_weights": config_dict["row_weights"],
            "col_weights": config_dict["col_weights"],
            "border": self.figure_conf.get("subplot_border", True),
        }

        groups = config_dict["groups"]
        if groups:
            plotter_kwargs["groups"] = groups

        pv_plotter = pv.Plotter(**plotter_kwargs)

        # Now you can place brain objects at specific positions
        pv_plotter.set_background(self.figure_conf["background_color"])

        brain_positions = config_dict["brain_positions"]

        # Computing the plot indexes

        map_limits = config_dict["colormap_limits"]

        # Geting the vmin and vmax for the current map
        vmin, vmax, map_name = map_limits[0, 0, 0][0]
        colormap = maps_dict[map_name]["colormap"]
        range_min = maps_dict[map_name]["range_min"]
        range_max = maps_dict[map_name]["range_max"]
        range_color = maps_dict[map_name]["range_color"]

        for (_map_idx, _obj_idx, view_idx), (row, col) in brain_positions.items():
            pv_plotter.subplot(row, col)
            # Set background color from figure configuration
            pv_plotter.set_background(self.figure_conf["background_color"])
            pv_plotter.add_text(
                self._build_subplot_title(valid_views[view_idx]),
                font_size=self.figure_conf["title_font_size"],
                position="upper_edge",
                color=self.figure_conf["title_font_color"],
                shadow=self.figure_conf["title_shadow"],
                font=self.figure_conf["title_font_type"],
            )

            # Add the brain surface mesh
            if "lh" in valid_views[view_idx]:
                prep_obj = visutils.prepare_list_obj_for_plotting(
                    obj_lh,
                    map_name,
                    colormap,
                    vmin=vmin,
                    vmax=vmax,
                    range_min=range_min,
                    range_max=range_max,
                    range_color=range_color,
                )

            elif "rh" in valid_views[view_idx]:
                prep_obj = visutils.prepare_list_obj_for_plotting(
                    obj_rh,
                    map_name,
                    colormap,
                    vmin=vmin,
                    vmax=vmax,
                    range_min=range_min,
                    range_max=range_max,
                    range_color=range_color,
                )

            elif "merg" in valid_views[view_idx]:
                prep_obj = visutils.prepare_list_obj_for_plotting(
                    all_objects,
                    map_name,
                    colormap,
                    vmin=vmin,
                    vmax=vmax,
                    range_min=range_min,
                    range_max=range_max,
                    range_color=range_color,
                )

            for tmp_obj in prep_obj:
                self._add_object_to_plotter(pv_plotter, tmp_obj, use_opacity)

            # Set the camera view
            self._set_subplot_camera(pv_plotter, valid_views[view_idx])

        # And place colorbars at their positions
        self._add_colorbars(pv_plotter, colorbar_list)

        # Handle final rendering - either save, display blocking, or display non-blocking
        visutils.finalize_plot(pv_plotter, save_mode, save_path, use_threading)

    ###########################################################################
    def plot_scene(
        self,
        scene_objects: (
            cltsurf.Surface
            | clttract.Tractogram
            | cltpts.PointsCloud
            | cltvol.ImageSlice
            | list
        ),
        scene_config: dict = None,
        views: str | tuple | dict | list = "dorsal",
        notebook: bool = False,
        colorbar: bool = True,
        colorbar_position: str = "right",
        use_opacity: bool = True,
        non_blocking: bool = False,
        save_path: str | None = None,
        config_file: str | Path | dict = None,
        window_size: tuple[int, int] | None = None,
        transparent_background: bool = False,
        scale: int = 1,
    ):
        """
        Plot a scene combining several objects with independent color settings.

        Unlike :meth:`plot`, which applies the same map settings to every object,
        this method renders all the objects together on each view, each one with its
        own map, colormap, limits and opacity, as described in ``scene_config``.

        Parameters
        ----------
        scene_objects : Surface, Tractogram, PointsCloud, ImageSlice or List
            Object or list of objects composing the scene. All of them are rendered
            on every requested view. An :class:`~clabtoolkit.volumetools.ImageSlice`
            (from :meth:`Volume.get_slice <clabtoolkit.volumetools.Volume.get_slice>` or
            :meth:`Volume.cutaway <clabtoolkit.volumetools.Volume.cutaway>`) is drawn
            in gray between the display limits of its volume, without lighting, with
            its outlines as tubes; its map is ``"intensity"``.

        scene_config : Dict, optional
            Per-object plotting settings (map name, colormap, value limits, value
            range, range color and opacity). Missing entries are completed with
            default values.

        views : str, tuple, dict or list, default "dorsal"
            Views to display. It can be a single view, a list of views or the name
            of one of the available layouts. A view can also be given as a
            direction: 3 numbers ``(dx, dy, dz)``, the direction from the objects
            toward the viewer in world axes (x right, y anterior, z superior), e.g.
            ``(-1, 1, 0.8)`` to look from the left-anterior-superior side into a
            ``"LAS"`` cutaway; or a dict ``{"direction": (dx, dy, dz), "up": (ux, uy,
            uz), "zoom": 1.0, "title": ""}`` where only ``"direction"`` is required
            (``up`` is the world direction shown upward, +z by default, +y for views
            from above or below). The camera then frames all the objects. In a list
            mixing names and directions, the named views come first.

        notebook : bool, default False
            Whether to render the plot in a Jupyter notebook environment.

        colorbar : bool, default True
            Whether to reserve space for the colorbars in the layout.

        colorbar_position : str, default "right"
            Position of the reserved colorbar space. Options are 'right' or 'bottom'.

        use_opacity : bool, default True
            Whether to apply the per-object opacity. If False, all the objects are
            rendered fully opaque.

        non_blocking : bool, default False
            If True, displays the plot in a non-blocking manner using threading.
            Only applicable when `notebook` is False and `save_path` is None.

        save_path : str, optional
            File path to save the rendered figure. If provided, the figure is saved
            instead of being displayed.

        config_file : str, Path or Dict, optional
            Custom configuration overriding the default plotting settings.

        window_size : tuple of int, optional
            Size of the figure in pixels (width, height). If None, notebook
            figures use PyVista's default window size
            (``pv.global_theme.window_size``, 1024 x 768 by default) so they fit
            in the cell output, while windows and saved figures use the size of
            the current monitor.

        transparent_background : bool, default False
            If True, the background pixels of the saved image get an alpha of 0, so
            the figure can be placed on any background. Only for raster images
            (``save_path`` ending in ``.png``, ``.jpg``...; PNG keeps the
            transparency, JPEG has none); the window shows the background color.

        scale : int, default 1
            Renders the saved image at ``window_size * scale`` pixels. Text and
            line widths scale with it, so the figure keeps its proportions:
            ``window_size=(1200, 1200), scale=2`` gives 2400 x 2400 pixels
            (20 cm wide at 300 dpi). Only for raster images.

        Returns
        -------
        None
            The function does not return any value. It either displays the plot or
            saves it to a file, depending on the parameters provided.

        Raises
        ------
        ValueError
            If ``scale`` is not a positive integer.

        Warns
        -----
        UserWarning
            If ``transparent_background`` or ``scale`` is given while the figure is
            not saved as a raster image (no ``save_path``, HTML or vector format):
            the option is ignored.

        Notes
        -----
        Colorbars are not drawn yet for scenes. The ``colorbar`` and
        ``colorbar_position`` parameters only reserve the corresponding space in the
        layout.

        Examples
        --------
        >>> plotter = BrainPlotter()
        >>> plotter.plot_scene([surf_lh, tractogram], views="merg-dorsal")
        >>>
        >>> # A cutaway seen from the left-anterior-superior side, into the notch
        >>> at, remove = (0, 10, 20), "LAS"
        >>> scene = vol.cutaway(at, remove) + [
        ...     vol.get_outline_surface(n).clip(at, remove) for n in vol.list_outlines()
        ... ]
        >>> plotter.plot_scene(
        ...     scene,
        ...     views=(-1, 1, 0.8),
        ...     save_path="cutaway.png",
        ...     window_size=(1200, 1200),
        ...     scale=2,
        ...     transparent_background=True,
        ... )
        """

        # Options of the saved image, checked before any rendering
        self._check_print_options(save_path, transparent_background, scale)

        # Loading custom configuration file if provided
        if config_file is not None:
            try:
                self._update_configs(config_file)

            except Exception as e:
                print(
                    f"Error loading configuration file: {e}. Using existing configurations."
                )

        # A single object is also a valid scene
        if not isinstance(scene_objects, list):
            scene_objects = [scene_objects]

        fin_obj_config = visutils.create_final_object_config(
            scene_objects, maps_config=scene_config
        )

        # Named views (from the views configuration) and views given as a direction
        view_names, direction_views = self._parse_scene_views(views)
        valid_views = []
        if view_names:
            valid_views = visutils.get_views_to_plot(self, view_names, ["lh", "rh"])

            # A scene draws every object on every view, so two view identifiers sharing
            # the same camera, such as "lh-dorsal" and "rh-dorsal", would only produce
            # duplicated subplots.
            valid_views = self._remove_duplicated_views(valid_views)
        subplot_titles = self._build_scene_titles(valid_views)

        # Direction views come after the named ones, with their own ids and titles
        direction_settings = {}
        for i, settings in enumerate(direction_views, start=1):
            view_id = f"direction-{i}"
            direction_settings[view_id] = settings
            valid_views.append(view_id)
            subplot_titles.append(settings["title"])

        colorbar_size = self.figure_conf["colorbar_size"]

        config_dict = vislayout.scene_layout(
            valid_views, colorbar, colorbar_position, colorbar_size
        )

        # Determine rendering mode based on save_path, environment, and threading preference
        save_mode, use_off_screen, use_notebook, use_threading = (
            visutils.determine_render_mode(save_path, notebook, non_blocking)
        )

        # Figure size: monitor size for windows and saved figures, smaller for notebooks
        window_size = visutils.resolve_window_size(window_size, use_notebook)

        # Create PyVista plotter with appropriate rendering mode
        plotter_kwargs = {
            "notebook": use_notebook,
            "window_size": window_size,
            "off_screen": use_off_screen,
            "shape": config_dict["shape"],
            "row_weights": config_dict["row_weights"],
            "col_weights": config_dict["col_weights"],
            "border": self.figure_conf.get("subplot_border", True),
        }

        groups = config_dict["groups"]
        if groups:
            plotter_kwargs["groups"] = groups

        pv_plotter = pv.Plotter(**plotter_kwargs)

        # Now you can place brain objects at specific positions
        pv_plotter.set_background(self.figure_conf["background_color"])

        brain_positions = config_dict["brain_positions"]

        # Prepare the objects once, they are the same for all the views. Each object
        # is paired with its own opacity because a single entry of the scene can
        # expand into several objects to plot.
        prep_obj = []
        obj_opacities = []
        for idx, obj in enumerate(scene_objects):
            obj_config = fin_obj_config[idx]

            prepared = visutils.prepare_list_obj_for_plotting(
                obj,
                obj_config["map_name"],
                obj_config["colormap"],
                vmin=obj_config["v_limits"][0],
                vmax=obj_config["v_limits"][1],
                range_min=obj_config["v_range"][0],
                range_max=obj_config["v_range"][1],
                range_color=obj_config["range_color"],
            )

            prep_obj.extend(prepared)
            obj_opacities.extend([obj_config["opacity"]] * len(prepared))

        for (_map_idx, _obj_idx, view_idx), (row, col) in brain_positions.items():
            pv_plotter.subplot(row, col)
            # Set background color from figure configuration
            pv_plotter.set_background(self.figure_conf["background_color"])

            if subplot_titles[view_idx]:
                pv_plotter.add_text(
                    subplot_titles[view_idx],
                    font_size=self.figure_conf["title_font_size"],
                    position="upper_edge",
                    color=self.figure_conf["title_font_color"],
                    shadow=self.figure_conf["title_shadow"],
                    font=self.figure_conf["title_font_type"],
                )

            for tmp_obj, opacity in zip(prep_obj, obj_opacities, strict=False):
                self._add_object_to_plotter(
                    pv_plotter, tmp_obj, use_opacity, opacity=opacity
                )

            # Set the camera view (after the objects: a direction view fits them)
            view_id = valid_views[view_idx]
            if view_id in direction_settings:
                self._set_direction_camera(pv_plotter, direction_settings[view_id])
            else:
                self._set_subplot_camera(pv_plotter, view_id)

        # Handle final rendering - either save, display blocking, or display non-blocking
        visutils.finalize_plot(
            pv_plotter,
            save_mode,
            save_path,
            use_threading,
            transparent_background=transparent_background,
            scale=scale,
        )

    ###############################################################################################
    @staticmethod
    def _check_print_options(
        save_path: str | None, transparent_background: bool, scale: int
    ) -> None:
        """
        Check the options of a saved image given to plot_scene.

        Parameters
        ----------
        save_path : str or None
            Path of the saved figure, or None when it is displayed.

        transparent_background : bool
            Whether the background of the saved image is transparent.

        scale : int
            Factor applied to the window size of the saved image.

        Raises
        ------
        ValueError
            If ``scale`` is not a positive integer.

        Warns
        -----
        UserWarning
            If an option is given but the figure is not saved as a raster image.

        Examples
        --------
        >>> BrainPlotter._check_print_options("fig.png", True, 2)  # fine
        >>> BrainPlotter._check_print_options("fig.png", False, 0)
        Traceback (most recent call last):
        ...
        ValueError: scale must be a positive integer, got 0.
        """
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, np.integer))
            or scale < 1
        ):
            raise ValueError(f"scale must be a positive integer, got {scale!r}.")

        given = []
        if transparent_background:
            given.append("transparent_background")
        if scale != 1:
            given.append("scale")
        if given and not visutils.is_raster_path(save_path):
            target = (
                "the figure is displayed"
                if not save_path
                else f"'{save_path}' is not a raster image"
            )
            warnings.warn(
                f"{' and '.join(given)} only apply to raster images (PNG, ...), "
                f"and {target}: ignored.",
                UserWarning,
                stacklevel=3,
            )

    ###############################################################################################
    def list_available_view_names(self) -> list[str]:
        """
        List available view names for dynamic view selection.

        Returns
        -------
        List[str]
            Available view names that can be used in views parameter:
            ['Lateral', 'Medial', 'Dorsal', 'Ventral', 'Rostral', 'Caudal'].

        Examples
        --------
        >>> plotter = BrainPlotter()
        >>> view_names = plotter.list_available_view_names()
        >>> print(f"Available views: {view_names}")
        """

        return visutils.list_available_view_names(self)

    ###############################################################################################
    def list_available_layouts(self) -> dict[str, dict[str, Any]]:
        """
        Display available visualization layouts and their configurations.

        Returns
        -------
        Dict[str, Dict[str, Any]]
            Dictionary containing detailed layout information for each configuration.
            Keys are configuration names, values contain shape, window_size,
            num_views, and views information.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> layouts = plotter.list_available_layouts()
        >>> print(f"Available layouts: {list(layouts.keys())}")
        >>>
        >>> # Access specific layout info
        >>> layout_info = layouts['8_views']
        >>> print(f"Shape: {layout_info['shape']}")
        >>> print(f"Views: {layout_info['num_views']}")
        """

        return visutils.list_available_layouts(self)

    ###############################################################################################
    def get_layout_details(self, views: str) -> dict[str, Any] | None:
        """
        Get detailed information about a specific layout configuration.

        Parameters
        ----------
        views : str
            Name of the configuration to examine.

        Returns
        -------
        Dict[str, Any] or None
            Detailed configuration information if found, None if configuration
            doesn't exist. Contains shape, window_size, and views information.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> details = plotter.get_layout_details("8_views")
        >>> if details:
        ...     print(f"Grid shape: {details['shape']}")
        ...     print(f"Views: {len(details['views'])}")
        >>>
        >>> # Handle non-existent configuration
        >>> details = plotter.get_layout_details("invalid_config")
        """

        return visutils.get_layout_details(self, views)

    ###############################################################################################
    def get_figure_config(self) -> dict[str, Any]:
        """
        Get the current figure configuration settings.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing all figure styling settings including
            background color, font settings, mesh properties, and colorbar options.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> fig_config = plotter.get_figure_config()
        >>> print(f"Background color: {fig_config['background_color']}")
        >>> print(f"Title font: {fig_config['title_font_type']}")
        """

        return visutils.get_figure_config(self)

    ###############################################################################################
    def _list_all_views_and_layouts(self) -> list[str]:
        """
        List available layout configurations from the loaded JSON file.

        Returns
        -------
        List[str]
            List of configuration names available for plotting.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> layouts = plotter._list_all_views_and_layouts()
        >>> print(layouts)
        ['8_views', '8_views_8x1', '8_views_1x8', '6_views', '6_views_6x1', '6_views_1x6', '4_views', '4_views_4x1', '4_views_1x4', '2_views', 'lateral', 'medial', 'dorsal', 'ventral', 'rostral', 'caudal']
        """

        all_views_and_layouts = visutils.list_multiviews_layouts(
            self
        ) + visutils.list_single_views(self)

        return all_views_and_layouts

    ###############################################################################################
    def _list_multiviews_layouts(self) -> list[str]:
        """
        List available multi-view configurations from the loaded JSON file.

        Returns
        -------
        List[str]
            List of multi-view configuration names available for plotting.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> multiviews = plotter._list_multiviews_layouts()
        >>> print(multiviews)
        ['8_views', '6_views', '4_views', '8_views_8x1', '6_views_6x1', '4_views_4x1', '8_views_1x8', '6_views_1x6', '4_views_1x4', '2_views']
        """

        return visutils.list_multiviews_layouts(self)

    ###############################################################################################
    def _list_single_views(self) -> list[str]:
        """
        List available single view names.

        """

        return visutils.list_single_views(self)

    ###############################################################################################
    def _create_threaded_plot(self, plotter: pv.Plotter) -> None:
        """
        Create and show plot in a separate thread for non-blocking visualization.

        Parameters
        ----------
        plotter : pv.Plotter
            PyVista plotter instance ready for display.
        """

        visutils.create_threaded_plot(plotter)

        print("Plot opened in separate window. Terminal remains interactive.")
        print("Note: Plot window may take a moment to appear.")

    ###############################################################################################
    def list_available_themes(self) -> None:
        """
        Display all available themes with descriptions and previews.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> plotter.list_available_themes()
        """

        themes = {
            "default": "Packaged default look shipped with clabtoolkit",
            "dark": "Dark background with white text",
            "light": "Light background with dark text",
            "high_contrast": "Maximum contrast for presentations",
            "minimal": "Clean, minimal styling",
            "publication": "Optimized for academic publications",
            "colorful": "Vibrant colors for engaging visuals",
        }

        print("🎨 Available Themes:")
        print("=" * 50)
        for i, (theme_name, description) in enumerate(themes.items(), 1):
            print(f"{i:2d}. {theme_name:12s} - {description}")

        print("\n💡 Usage:")
        print("   plotter.apply_theme('light')     # Apply light theme")
        print("   plotter.apply_theme('publication', auto_save=False)  # Don't save")
        print("=" * 50)

    ###############################################################################################
    def _get_valid_views(self, views: str | list[str]) -> list[str]:
        """
        Get valid view names from the provided views parameter.

        Parameters
        ----------
        views : str or List[str]
            Either a single view name or a list of view names.

        Returns
        -------
        List[str]
            List of valid view names.

        Raises
        ------
        ValueError
            If no valid views are found.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> valid_views = plotter._get_valid_views("8_views")
        >>> print(valid_views)
        ['lateral', 'medial', 'dorsal', 'ventral', 'rostral', 'caudal']
        """

        return visutils.get_valid_views(self, views)

    ###############################################################################################
    def update_figure_config(self, auto_save: bool = False, **kwargs) -> None:
        """
        Update figure configuration parameters with validation and automatic saving.

        This method allows you to easily customize the visual appearance of your
        brain plots by updating styling parameters like colors, fonts, and mesh properties.

        Parameters
        ----------
        auto_save : bool, default False
            Whether to automatically save changes to the JSON configuration file.

        **kwargs : dict
            Figure configuration parameters to update. Valid parameters include:

            **Background & Colors:**
            - background_color : str (e.g., "black", "white", "#1e1e1e")
            - title_font_color : str (e.g., "white", "black", "#ffffff")
            - colorbar_font_color : str (e.g., "white", "black", "#ffffff")

            **Title Settings:**
            - title_font_type : str (e.g., "arial", "times", "courier")
            - title_font_size : int (6-30, default: 11)
            - title_shadow : bool (True/False)

            **Colorbar Settings:**
            - colorbar_font_type : str (e.g., "arial", "times", "courier")
            - colorbar_font_size : int (6-20, default: 10)
            - colorbar_title_font_size : int (8-25, default: 12)
            - colorbar_outline : bool (True/False)
            - colorbar_n_labels : int (3-15, default: 11)

            **Mesh Properties:**
            - mesh_ambient : float (0.0-1.0, default: 0.2)
            - mesh_diffuse : float (0.0-1.0, default: 0.6)
            - mesh_specular : float (0.0-1.0, default: 0.4)
            - mesh_specular_power : int (1-100, default: 50)
            - mesh_smooth_shading : bool (True/False)

        Raises
        ------
        ValueError
            If invalid parameter names or values are provided.

        TypeError
            If parameter values are of incorrect type.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>>
        >>> # Change background to white with black text
        >>> plotter.update_figure_config(
        ...     background_color="white",
        ...     title_font_color="black",
        ...     colorbar_font_color="black"
        ... )
        >>>
        >>> # Increase font sizes
        >>> plotter.update_figure_config(
        ...     title_font_size=14,
        ...     colorbar_font_size=12,
        ...     colorbar_title_font_size=18
        ... )
        >>>
        >>> # Adjust mesh lighting for better visibility
        >>> plotter.update_figure_config(
        ...     mesh_ambient=0.3,
        ...     mesh_diffuse=0.7,
        ...     mesh_specular=0.2
        ... )
        """

        visutils.update_figure_config(self, auto_save, **kwargs)

    ###############################################################################################
    def apply_theme(self, theme_name: str, auto_save: bool = False) -> None:
        """
        Apply predefined visual themes to quickly customize plot appearance.

        Parameters
        ----------
        theme_name : str
            Name of the theme to apply. Available themes:
            - "default" : Packaged default look shipped with clabtoolkit
            - "dark" : Dark background with white text
            - "light" : Light background with dark text
            - "high_contrast" : Maximum contrast for presentations
            - "minimal" : Clean, minimal styling
            - "publication" : Optimized for academic publications
            - "colorful" : Vibrant colors for engaging visuals

        auto_save : bool, default False
            Whether to automatically save theme to configuration file.

        Raises
        ------
        ValueError
            If theme_name is not recognized.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>>
        >>> # Apply light theme for presentations
        >>> plotter.apply_theme("light")
        >>>
        >>> # Use high contrast for better visibility
        >>> plotter.apply_theme("high_contrast")
        >>>
        >>> # Publication-ready styling
        >>> plotter.apply_theme("publication")
        """

        visutils.apply_theme(self, theme_name, auto_save)

    ###############################################################################################
    def list_figure_config_options(self) -> None:
        """
        Display all available figure configuration parameters with descriptions.

        Shows parameter names, types, valid ranges, and examples to help users
        understand what can be customized.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> plotter.list_figure_config_options()
        """

        visutils.list_figure_config_options(self)

    def reset_figure_config(self, auto_save: bool = True) -> None:
        """
        Reset figure configuration to default values.

        The baseline is read from the ``default`` theme of the ``themes_conf``
        section of the configuration file, so it stays in sync with the
        packaged configuration instead of being duplicated in the source code.

        Parameters
        ----------
        auto_save : bool, default True
            Whether to automatically save reset configuration to file.

        Raises
        ------
        KeyError
            If the configuration does not define a theme named ``default``.

        Examples
        --------
        >>> plotter = BrainPlotter()
        >>> plotter.reset_figure_config()  # Reset to defaults
        """

        visutils.reset_figure_config(self, auto_save)

    def reload_config(self) -> None:
        """
        Reload the configuration file to pick up any changes.

        Useful when the configuration file is modified while the plotter is in use.
        The figure, objects, views, layouts and themes sections are replaced by the
        content of the file, so changes that were not saved are lost.

        Raises
        ------
        FileNotFoundError
            If the configuration file no longer exists.

        ValueError
            If the configuration file does not contain valid JSON.

        KeyError
            If a required section of the configuration file is missing.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> # ... modify configs.json externally ...
        >>> plotter.reload_config()  # Pick up the changes
        """

        visutils.reload_config(self)

    def save_config(self, config_file: str | Path = None) -> None:
        """
        Save the current configuration to a JSON file.

        Every configuration section is written out, not just ``figure_conf``
        and ``views_conf``, so saving never strips ``objs_conf``,
        ``layouts_conf`` or ``themes_conf`` from the file.

        Writing into the installed package is refused: if ``config_file`` still
        points at the configuration shipped with clabtoolkit, the write is
        redirected to the user configuration directory so a stock installation
        cannot be damaged. ``self.config_file`` is updated to whichever file was
        written.

        Parameters
        ----------
        config_file : str or Path, optional
            Destination file. Defaults to ``self.config_file``. An explicit path
            is used as given and is never redirected.

        Raises
        ------
        IOError
            If unable to write to configuration file.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> plotter.update_figure_config(background_color="white", auto_save=False)
        >>> plotter.save_config()  # Manually save changes
        >>> plotter.save_config("other_configs.json")  # Save to a different file
        """

        visutils.save_config(self, config_file)

    def preview_theme(self, theme_name: str) -> None:
        """
        Preview a theme's parameters without applying them.

        Parameters
        ----------
        theme_name : str
            Name of the theme to preview.

        Examples
        --------
        >>> plotter = BrainPlotter("configs.json")
        >>> plotter.preview_theme("light")  # See what light theme would change
        """

        visutils.preview_theme(self, theme_name)


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############          Section 2: Orthogonal viewer of images and parcellations          ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class OrthoViewer:
    """
    Interactive orthogonal viewer (axial, coronal, sagittal and 3D) based on PyVista.

    The window is split in four panels: three 2D slice views and a 3D view showing the
    three orthogonal planes. With ``view3d=False`` it only has the three 2D views, in
    a row. Volumes are reoriented to the closest RAS+ orientation and
    shown in world (mm) coordinates, so an image and a parcellation that live on different
    grids are overlaid correctly (the parcellation is resampled with nearest neighbor).

    Interaction (interactive windows only):

    - Left click / drag in any 2D view: move the cursor (updates the other two views).
    - Mouse wheel in a 2D view: step through the slices of that view.
    - Right drag / wheel in the 3D view: standard PyVista camera interaction.
    - Key ``l``: toggle the parcellation overlay. Key ``h``: toggle the crosshair.
    - Key ``o``: toggle the outlines of the surfaces.

    Parameters
    ----------
    image : str, Path, nibabel image, np.ndarray or Volume, optional
        Intensity volume (3D; only the first volume of a 4D image is used). It is
        shown in gray levels. If it is a Parcellation object, or if it is the only
        volume and a ``color_table`` is given, it is taken as the parcellation. A
        :class:`~clabtoolkit.volumetools.Volume` brings its outlines with it.
    parcellation : str, Path, nibabel image, np.ndarray or Parcellation, optional
        Label volume, shown with the colors of its color table. At least one of
        ``image`` and ``parcellation`` is required.
    color_table : str, Path, dict or ColorTableLoader, optional
        Color table of the parcellation (TSV/LUT file or dictionary with ``index``, and
        optionally ``name``, ``color`` and ``opacity``). If None, the sidecar ``.tsv``/``.lut``
        file of the parcellation is used when present, otherwise distinguishable colors
        are generated automatically.
    image_affine, parcellation_affine : np.ndarray, optional
        Affines, only used when the corresponding input is a numpy array. Default: identity.
    cmap : str, default "gray"
        Matplotlib colormap used for the intensity image.
    clim : tuple of float, optional
        Intensity window ``(min, max)``. Default: 0.5 and 99.5 percentiles.
    parc_opacity : float, default 0.6 (1.0 when there is no image)
        Global opacity of the parcellation overlay (multiplied by the per-region opacity of
        the color table).
    background_label : int, default 0
        Label that is never drawn.
    radiological : bool, default False
        Radiological convention (patient's right on the left of the screen).
    show_crosshair : bool, default True
        Draw the crosshair in the 2D views.
    view3d : bool, default True
        Layout of the window. With True, a 2x2 grid with the three 2D views and the 3D
        view. With False, the three 2D views in a row (1x3), without the 3D view; the
        information of the cursor is then shown in the axial view.
    window_size : tuple of int, optional
        Size of the window in pixels. Default: (1200, 900) with the 3D view and
        (1500, 520) without it.
    title : str, optional
    off_screen : bool, default False
        Render without opening a window (useful to save screenshots).
    notebook : bool, optional
        Where to display the viewer. ``False`` always opens a separate (native) window,
        even when running inside Jupyter; ``True`` embeds it in the notebook (needs the
        PyVista trame backend, and mouse picking is not available there). Default None:
        PyVista decides (inline in Jupyter, a window elsewhere).
    surfaces : Surface, str, Path, pv.PolyData, tuple, list or dict, optional
        Surfaces drawn as outlines: their intersection with the slice of each 2D view
        (and with the planes of the 3D view), updated when the cursor moves. One surface,
        a list of them, or a dictionary ``{name: surface}``. Each surface is a
        :class:`~clabtoolkit.surfacetools.Surface`, a surface file, a PyVista mesh or a
        ``(vertices, faces)`` pair. Colors are chosen automatically; for other colors or
        line widths, add the outlines to a :class:`~clabtoolkit.volumetools.Volume` with
        :meth:`~clabtoolkit.volumetools.Volume.add_outline` and give it as ``image``.
    surface_space : {"scanner", "tkras"}, default "scanner"
        Space of ``surfaces``. FreeSurfer surfaces (pial, white, BEM ``*.surf``) are in
        tkRAS space: use ``"tkras"``. The shift to the scanner space of the image
        is taken from ``surface_cras``, else from the image when it is a FreeSurfer
        image (.mgz/.mgh), else from the header of the surface files.
    surface_cras : str, Path or array, optional
        A ``talairach.lta`` file, the 3 c_ras values or a 4x4 matrix, for
        ``surface_space="tkras"`` (see :meth:`Surface.apply_cras`). Needed only when
        neither the image nor the surface files record the c_ras.
    surfaces_3d : bool, default False
        Also draw the whole surfaces, semi-transparent, in the 3D view.

    Examples
    --------
    >>> from clabtoolkit.visualizationtools import OrthoViewer
    >>> viewer = OrthoViewer("T1w.nii.gz", "aparc+aseg.nii.gz", off_screen=True)
    >>> viewer.set_cursor((10.0, -20.0, 15.0))
    >>> viewer.screenshot("ortho.png")
    >>> viewer.close()
    >>>
    >>> # Quality check of FreeSurfer surfaces on the T1 image
    >>> OrthoViewer("mri/T1.mgz", surfaces=["surf/lh.pial", "surf/lh.white"],
    ...             surface_space="tkras").show()
    """

    def __init__(
        self,
        image: str | Path | nib.spatialimages.SpatialImage | np.ndarray | None = None,
        parcellation: (
            str
            | Path
            | nib.spatialimages.SpatialImage
            | np.ndarray
            | cltparc.Parcellation
            | None
        ) = None,
        color_table: str | Path | dict | cltcol.ColorTableLoader | None = None,
        *,
        image_affine: np.ndarray | None = None,
        parcellation_affine: np.ndarray | None = None,
        cmap: str = "gray",
        clim: tuple[float, float] | None = None,
        parc_opacity: float | None = None,
        background_label: int = 0,
        radiological: bool = False,
        show_crosshair: bool = True,
        view3d: bool = True,
        window_size: tuple[int, int] | None = None,
        title: str | None = None,
        off_screen: bool = False,
        notebook: bool | None = False,
        surfaces: Any = None,
        surface_space: str = "scanner",
        surface_cras: Any = None,
        surfaces_3d: bool = False,
    ):
        if image is None and parcellation is None:
            raise ValueError("Provide at least one of 'image' or 'parcellation'.")

        # A Volume brings its outlines; work on a copy so the user's object is unchanged
        volume = None
        if isinstance(image, cltvol.Volume):
            volume = image.copy()
            image = nib.Nifti1Image(volume.data, volume.affine)

        # A parcellation given as the image: a Parcellation object, or a volume that
        # comes with a color table
        if isinstance(image, cltparc.Parcellation):
            if parcellation is not None:
                raise TypeError(
                    "'image' is a Parcellation object: give the intensity image as "
                    "'image' and the parcellation as 'parcellation'."
                )
            parcellation, image = image, None
        elif image is not None and parcellation is None and color_table is not None:
            parcellation, image = image, None
        if not 0.0 <= (parc_opacity if parc_opacity is not None else 0.5) <= 1.0:
            raise ValueError("parc_opacity must be between 0 and 1.")

        self.radiological = radiological
        self.cmap = cmap
        self.background_label = int(background_label)
        self.parc_opacity = (
            parc_opacity
            if parc_opacity is not None
            else (0.6 if image is not None else 1.0)
        )
        self._show_crosshair = show_crosshair
        self._show_labels = True

        self._prepare_volumes(
            image, parcellation, color_table, image_affine, parcellation_affine
        )
        self._prepare_geometry()
        self._prepare_color_lookup()
        self._prepare_outlines(
            volume, image, image_affine, surfaces, surface_space, surface_cras
        )
        self._surfaces_3d = bool(surfaces_3d)

        self.view3d = bool(view3d)
        if window_size is None:
            window_size = (1200, 900) if self.view3d else (1500, 520)

        # Intensity window
        self.clim = None
        if self._img is not None:
            self.clim = (
                tuple(clim)
                if clim is not None
                else visutils.ortho_default_clim(self._img)
            )

        self._ijk = (
            np.array(self._shape) // 2
        )  # cursor, voxel indices of the displayed grid
        self._drag_axis: int | None = None
        self._tags: dict[str, int] = {}

        self._build_scene(window_size, title, off_screen, notebook)
        self._refresh()

    ################################################################################################
    # Data preparation
    ################################################################################################
    def _prepare_volumes(
        self, image, parcellation, color_table, image_affine, parc_affine
    ) -> None:
        """Load both inputs, put them on a common grid and reorient them to RAS+."""
        img_nii = (
            visutils.ortho_load_image(image, image_affine)
            if image is not None
            else None
        )

        # --- parcellation (through the Parcellation class, which resolves color tables)
        self._table = None
        parc_nii = None
        if parcellation is not None:
            if isinstance(parcellation, cltparc.Parcellation):
                parc = parcellation
            elif isinstance(parcellation, (str, Path)):
                parc = cltparc.Parcellation(str(parcellation), color_table=color_table)
            elif isinstance(parcellation, nib.spatialimages.SpatialImage):
                parc = cltparc.Parcellation(
                    np.rint(np.asanyarray(parcellation.dataobj)).astype(np.int32),
                    color_table=color_table,
                    affine=parcellation.affine,
                )
            elif isinstance(parcellation, np.ndarray):
                parc = cltparc.Parcellation(
                    np.rint(parcellation).astype(np.int32),
                    color_table=color_table,
                    affine=parc_affine,
                )
            else:
                raise TypeError(
                    "parcellation must be a path, a nibabel image, a numpy array or a "
                    f"Parcellation, got {type(parcellation)}"
                )
            if parc.data.ndim != 3:
                raise ValueError("The parcellation must be a 3D volume.")

            table = {
                "index": list(parc.index),
                "name": list(parc.name),
                "color": list(parc.color),
                "opacity": list(parc.opacity),
            }
            # An explicit table overrides the one carried by a Parcellation object.
            if color_table is not None and isinstance(
                parcellation, cltparc.Parcellation
            ):
                ctab = (
                    color_table
                    if isinstance(color_table, cltcol.ColorTableLoader)
                    else cltcol.ColorTableLoader(color_table)
                )
                table = {
                    "index": list(ctab.index),
                    "name": list(ctab.name),
                    "color": list(ctab.color),
                    "opacity": list(ctab.opacity),
                }
            self._table = table
            parc_nii = nib.Nifti1Image(parc.data.astype(np.int32), parc.affine)

        # --- common grid: the image defines it when present
        if img_nii is not None and parc_nii is not None:
            same = parc_nii.shape == img_nii.shape and np.allclose(
                parc_nii.affine, img_nii.affine, atol=1e-4
            )
            if not same:
                parc_nii = resample_from_to(
                    parc_nii, (img_nii.shape, img_nii.affine), order=0
                )
                parc_nii = nib.Nifti1Image(
                    np.rint(np.asanyarray(parc_nii.dataobj)).astype(np.int32),
                    img_nii.affine,
                )

        ref = img_nii if img_nii is not None else parc_nii
        self._ref_affine = (
            ref.affine.copy()
        )  # original grid, used to report voxel indices

        self._img = self._parc = None
        if img_nii is not None:
            self._img, self._affine = visutils.ortho_canonical(img_nii)
        if parc_nii is not None:
            self._parc, self._affine = visutils.ortho_canonical(parc_nii)
        self._shape = (self._img if self._img is not None else self._parc).shape

    ################################################################################################
    def _prepare_geometry(self) -> None:
        """Spacing and position of the voxel centers in world space."""
        lin = self._affine[:3, :3]
        off_diag = np.abs(lin - np.diag(np.diag(lin))).max()
        self._oblique = bool(off_diag > 1e-3 * max(np.abs(np.diag(lin)).max(), 1e-12))
        if self._oblique:
            warnings.warn(
                "The volume has an oblique orientation: it is displayed along its voxel axes.",
                stacklevel=3,
            )
        self._spacing = np.sqrt((lin**2).sum(axis=0))
        self._origin = self._affine[:3, 3].astype(float)  # center of voxel (0, 0, 0)
        lo = self._origin - self._spacing / 2
        hi = self._origin + self._spacing * (np.array(self._shape) - 0.5)
        self._bounds = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        self._eps = 0.05 * self._spacing.min()  # lifts overlays above the image planes

    ################################################################################################
    def _prepare_color_lookup(self) -> None:
        """Map every voxel of the parcellation to a row of an RGBA table (row 0 = transparent)."""
        self._row_vol = None
        if self._parc is None:
            return
        self._row_vol, self._rgba_table, self._label_names = (
            visutils.ortho_color_lookup(self._parc, self._table, self.background_label)
        )

    ################################################################################################
    def _prepare_outlines(
        self, volume, image, image_affine, surfaces, surface_space, surface_cras
    ) -> None:
        """Collect the outlines: those of a Volume given as image, plus ``surfaces``."""
        self._outlines: dict[str, dict[str, Any]] = {}
        self._show_outlines = True
        if volume is None and surfaces is None:
            return

        if volume is None:
            # The volume checks the space of the surfaces (and knows the c_ras of
            # FreeSurfer images); the parcellation stands in when there is no image
            volume = (
                cltvol.Volume(image, affine=image_affine)
                if image is not None
                else cltvol.Volume(self._parc.astype(np.float32), self._affine)
            )

        if surfaces is not None:
            if isinstance(surfaces, dict):
                items = list(surfaces.items())
            elif isinstance(surfaces, list):
                items = [(None, surf) for surf in surfaces]
            else:
                items = [(None, surfaces)]
            for name, surf in items:
                volume.add_outline(
                    surf, name=name, space=surface_space, cras=surface_cras
                )

        self._outlines = {
            name: volume.get_outline(name) for name in volume.list_outlines()
        }
        if self._outlines and self._oblique:
            warnings.warn(
                "The outlines may not match the oblique image, which is displayed along "
                "its voxel axes.",
                stacklevel=3,
            )

    ################################################################################################
    # Scene
    ################################################################################################
    def _camera_side(self, axis: int) -> int:
        """Sign of the camera position along ``axis`` for the 2D views."""
        return visutils.ortho_camera_side(axis, self.radiological)

    def _make_plane(self, axis: int, name: str) -> pv.ImageData:
        """Create an empty one-voxel-thick plane (cell data) normal to ``axis``."""
        b, c = visutils.ORTHO_PLANE_AXES[axis]
        dims = [1, 1, 1]
        dims[b], dims[c] = self._shape[b] + 1, self._shape[c] + 1
        spacing = [1.0, 1.0, 1.0]
        spacing[b], spacing[c] = self._spacing[b], self._spacing[c]
        origin = [0.0, 0.0, 0.0]
        origin[b] = self._origin[b] - self._spacing[b] / 2
        origin[c] = self._origin[c] - self._spacing[c] / 2
        origin[axis] = self._origin[axis]
        plane = pv.ImageData(
            dimensions=tuple(dims), spacing=tuple(spacing), origin=tuple(origin)
        )
        n_cells = self._shape[b] * self._shape[c]
        if name == "intensity":
            plane.cell_data[name] = np.zeros(n_cells, dtype=np.float32)
        else:
            plane.cell_data[name] = np.zeros((n_cells, 4), dtype=np.uint8)
        return plane

    def _edge_labels(self, axis: int) -> tuple[str, str, str, str]:
        """(left, right, top, bottom) orientation letters of a 2D view."""
        return visutils.ortho_edge_labels(axis, self.radiological)

    def _build_scene(self, window_size, title, off_screen, notebook=None) -> None:
        shape, positions = visutils.ortho_view_layout(self.view3d)
        pl = pv.Plotter(
            shape=shape,
            window_size=list(window_size),
            off_screen=off_screen,
            notebook=notebook,
            title=title or "clabtoolkit OrthoViewer",
        )
        self.plotter = pl
        self._planes_img: dict[int, pv.ImageData] = {}
        self._planes_lab: dict[int, pv.ImageData] = {}
        self._lab_actors: list = []
        self._cross: dict[int, pv.PolyData] = {}
        self._cross_actors: list = []
        self._view_texts: dict[int, Any] = {}
        self._renderers: dict[int, Any] = {}
        self._prepare_outline_cutters()

        for axis in (0, 1, 2):
            if self._img is not None:
                self._planes_img[axis] = self._make_plane(axis, "intensity")
            if self._parc is not None:
                self._planes_lab[axis] = self._make_plane(axis, "rgba")
            cross = pv.PolyData(np.zeros((4, 3)))
            cross.lines = np.array([2, 0, 1, 2, 2, 3])
            self._cross[axis] = cross

        def add_planes(axis: int) -> None:
            if axis in self._planes_img:
                pl.add_mesh(
                    self._planes_img[axis],
                    scalars="intensity",
                    preference="cell",
                    cmap=self.cmap,
                    clim=self.clim,
                    show_scalar_bar=False,
                    lighting=False,
                )
            if axis in self._planes_lab:
                actor = pl.add_mesh(
                    self._planes_lab[axis],
                    scalars="rgba",
                    rgb=True,
                    preference="cell",
                    show_scalar_bar=False,
                    lighting=False,
                )
                self._lab_actors.append(actor)

        # 2D views
        for axis, (row, col) in positions.items():
            pl.subplot(row, col)
            ren = pl.renderer
            self._renderers[axis] = ren
            pl.set_background("black")
            add_planes(axis)
            actor = pl.add_mesh(
                self._cross[axis],
                color="yellow",
                line_width=1.5,
                lighting=False,
                show_scalar_bar=False,
            )
            self._cross_actors.append(actor)
            for name in self._outlines:
                self._add_outline_actor(name, self._outline_polys[(name, axis)])

            side = self._camera_side(axis)
            center = np.array(
                [(self._bounds[2 * i] + self._bounds[2 * i + 1]) / 2 for i in range(3)]
            )
            normal = np.zeros(3)
            normal[axis] = side
            up = np.array([0.0, 0.0, 1.0]) if axis != 2 else np.array([0.0, 1.0, 0.0])
            ren.enable_parallel_projection()
            ren.camera.focal_point = center
            ren.camera.position = center + normal * 1000.0
            ren.camera.up = up
            ren.reset_camera()

            left, right, top, bottom = self._edge_labels(axis)
            visutils.ortho_make_text(
                ren, left, 0.02, 0.5, "left", "center", 16, (1, 1, 0.4)
            )
            visutils.ortho_make_text(
                ren, right, 0.98, 0.5, "right", "center", 16, (1, 1, 0.4)
            )
            visutils.ortho_make_text(
                ren, top, 0.5, 0.97, "center", "top", 16, (1, 1, 0.4)
            )
            visutils.ortho_make_text(
                ren, bottom, 0.5, 0.03, "center", "bottom", 16, (1, 1, 0.4)
            )
            self._view_texts[axis] = visutils.ortho_make_text(
                ren, "", 0.02, 0.98, "left", "top", 11
            )

        # 3D view, or the information of the cursor in the axial view
        if not self.view3d:
            self._info_text = visutils.ortho_make_text(
                self._renderers[2], "", 0.02, 0.02, "left", "bottom", 11
            )
            self._add_outline_legend(self._renderers[2])
            pl.add_key_event("l", self.toggle_labels)
            pl.add_key_event("h", self.toggle_crosshair)
            pl.add_key_event("o", self.toggle_outlines)
            return

        pl.subplot(1, 1)
        pl.set_background("black")
        for axis in (0, 1, 2):
            add_planes(axis)
        pl.add_mesh(
            pv.Box(bounds=self._bounds),
            style="wireframe",
            color="gray",
            opacity=0.5,
            lighting=False,
        )
        for name, settings in self._outlines.items():
            for axis in (0, 1, 2):
                self._add_outline_actor(name, self._outline_polys_3d[(name, axis)])
            if self._surfaces_3d:
                pl.add_mesh(
                    settings["mesh"],
                    color=settings["color"],
                    opacity=0.35,
                    smooth_shading=True,
                    show_scalar_bar=False,
                )
        pl.view_isometric()
        self._renderers[3] = pl.renderer
        self._add_outline_legend(pl.renderer)
        self._info_text = visutils.ortho_make_text(
            pl.renderer, "", 0.02, 0.02, "left", "bottom", 11
        )
        visutils.ortho_make_text(
            pl.renderer, "3D", 0.98, 0.98, "right", "top", 11, (0.7, 0.7, 0.7)
        )

        pl.add_key_event("l", self.toggle_labels)
        pl.add_key_event("h", self.toggle_crosshair)
        pl.add_key_event("o", self.toggle_outlines)

    def _prepare_outline_cutters(self) -> None:
        """One cutter per outline and per axis, reused at every move of the cursor."""
        self._outline_cutters: dict[tuple[str, int], tuple[Any, Any]] = {}
        self._outline_polys: dict[tuple[str, int], pv.PolyData] = {}
        self._outline_polys_3d: dict[tuple[str, int], pv.PolyData] = {}
        self._outline_actors: list = []
        self._outline_at: dict[int, float] = {}
        for name, settings in self._outlines.items():
            for axis in (0, 1, 2):
                normal = [0.0, 0.0, 0.0]
                normal[axis] = 1.0
                plane = vtk.vtkPlane()
                plane.SetNormal(*normal)
                cutter = vtk.vtkCutter()
                cutter.SetCutFunction(plane)
                cutter.SetInputData(settings["mesh"])
                self._outline_cutters[(name, axis)] = (plane, cutter)
                self._outline_polys[(name, axis)] = pv.PolyData()
                self._outline_polys_3d[(name, axis)] = pv.PolyData()

    def _add_outline_actor(self, name: str, poly: pv.PolyData) -> None:
        """Add the lines of an outline to the current subplot (they may be empty)."""
        settings = self._outlines[name]
        actor = pv.Actor(mapper=pv.DataSetMapper(poly))
        actor.prop.color = settings["color"]
        actor.prop.line_width = settings["width"]
        actor.prop.lighting = False
        actor.SetVisibility(self._show_outlines)
        self.plotter.add_actor(actor, reset_camera=False)
        self._outline_actors.append(actor)

    def _add_outline_legend(self, renderer) -> None:
        """Names of the outlines, in their colors, at the bottom right of a view."""
        for i, (name, settings) in enumerate(reversed(self._outlines.items())):
            text = visutils.ortho_make_text(
                renderer,
                name,
                0.98,
                0.02 + 0.05 * i,
                "right",
                "bottom",
                11,
                settings["color"],
            )
            self._outline_actors.append(text)  # hidden with the outlines

    def _update_outlines(self, axis: int, value: float) -> None:
        """Intersect the outlines with the plane normal to ``axis`` at ``value`` (mm)."""
        lift = self._camera_side(axis) * 2 * self._eps
        for name in self._outlines:
            plane, cutter = self._outline_cutters[(name, axis)]
            origin = [0.0, 0.0, 0.0]
            origin[axis] = value
            plane.SetOrigin(*origin)
            cutter.Update()
            lines = pv.wrap(cutter.GetOutput())
            self._outline_polys_3d[(name, axis)].copy_from(lines, deep=True)
            poly = self._outline_polys[(name, axis)]
            poly.copy_from(lines, deep=True)
            if poly.n_points:
                # lifted above the image and the labels, below the crosshair
                points = np.array(poly.points)
                points[:, axis] += lift
                poly.points = points
        self._outline_at[axis] = value

    ################################################################################################
    # State / refresh
    ################################################################################################
    def _world(self) -> np.ndarray:
        return self._origin + self._ijk * self._spacing

    def _render(self) -> None:
        """Render the window, unless it was closed."""
        if not getattr(self.plotter, "_closed", False):
            self.plotter.render()

    def _refresh(self) -> None:
        """Push the cursor position to every plane, crosshair and text."""
        world = self._world()
        lo = np.array(self._bounds[0::2])
        hi = np.array(self._bounds[1::2])

        for axis in (0, 1, 2):
            i = int(self._ijk[axis])
            b, c = visutils.ORTHO_PLANE_AXES[axis]
            side = self._camera_side(axis)
            # Basic indexing, not np.take: the reoriented volumes are views with negative
            # strides (e.g. FreeSurfer LIA images), on which np.take copies the whole
            # volume first (~80 ms for 256^3 instead of < 1 ms)
            index = [slice(None)] * 3
            index[axis] = i
            index = tuple(index)

            if axis in self._planes_img:
                plane = self._planes_img[axis]
                plane.origin = (
                    *visutils.ortho_set_axis(plane.origin, axis, world[axis]),
                )
                plane.cell_data["intensity"] = self._img[index].ravel(order="F")
                plane.Modified()

            if axis in self._planes_lab:
                plane = self._planes_lab[axis]
                plane.origin = (
                    *visutils.ortho_set_axis(
                        plane.origin, axis, world[axis] + side * self._eps
                    ),
                )
                rows = self._row_vol[index].ravel(order="F")
                rgba = self._rgba_table[rows].copy()
                rgba[:, 3] = (rgba[:, 3] * self.parc_opacity).astype(np.uint8)
                plane.cell_data["rgba"] = rgba
                plane.Modified()

            # crosshair: two segments through the cursor, lifted above the overlays
            z = world[axis] + side * 3 * self._eps
            pts = np.zeros((4, 3))
            pts[0, b], pts[0, c] = lo[b], world[c]
            pts[1, b], pts[1, c] = hi[b], world[c]
            pts[2, b], pts[2, c] = world[b], lo[c]
            pts[3, b], pts[3, c] = world[b], hi[c]
            pts[:, axis] = z
            self._cross[axis].points = pts

            self._view_texts[axis].SetInput(
                f"{visutils.ORTHO_VIEW_NAMES[axis]}  {i + 1}/{self._shape[axis]}"
            )

            # outlines: only where the slice moved (slicing large surfaces takes time)
            if self._outlines and self._outline_at.get(axis) != world[axis]:
                self._update_outlines(axis, float(world[axis]))

        self._info_text.SetInput(self._describe_cursor())
        self._render()

    def _describe_cursor(self) -> str:
        world = self._world()
        ijk = tuple(int(i) for i in self._ijk)
        orig = np.rint(np.linalg.inv(self._ref_affine) @ np.append(world, 1.0))[
            :3
        ].astype(int)
        lines = [
            f"xyz (mm): {world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}    "
            f"ijk: {orig[0]}, {orig[1]}, {orig[2]}"
        ]
        if self._img is not None:
            lines.append(f"intensity: {self._img[ijk]:.4g}")
        if self._parc is not None:
            code = int(self._parc[ijk])
            if code == self.background_label:
                lines.append(f"label: {code} (background)")
            else:
                lines.append(f"label: {code}  {self._label_names.get(code, '')}")
        return "\n".join(lines)

    ################################################################################################
    # Public API
    ################################################################################################
    @property
    def cursor(self) -> tuple[float, float, float]:
        """Cursor position in world coordinates (mm)."""
        return tuple(float(v) for v in self._world())

    def set_cursor(self, world: tuple[float, float, float] | np.ndarray) -> None:
        """
        Move the cursor to a world position (mm); it snaps to the closest voxel and is
        clipped to the volume.
        """
        world = np.asarray(world, dtype=float)
        if world.shape != (3,):
            raise ValueError("world must contain three coordinates (x, y, z).")
        ijk = np.rint((world - self._origin) / self._spacing).astype(int)
        self._ijk = np.clip(ijk, 0, np.array(self._shape) - 1)
        self._refresh()

    def toggle_labels(self) -> None:
        """Show/hide the parcellation overlay."""
        self._show_labels = not self._show_labels
        for actor in self._lab_actors:
            actor.SetVisibility(self._show_labels)
        self._render()

    def toggle_crosshair(self) -> None:
        """Show/hide the crosshair of the 2D views."""
        self._show_crosshair = not self._show_crosshair
        for actor in self._cross_actors:
            actor.SetVisibility(self._show_crosshair)
        self._render()

    def toggle_outlines(self) -> None:
        """Show/hide the outlines of the surfaces."""
        self._show_outlines = not self._show_outlines
        for actor in self._outline_actors:
            actor.SetVisibility(self._show_outlines)
        self._render()

    @property
    def outlines(self) -> list[str]:
        """Names of the outlines drawn by the viewer."""
        return list(self._outlines)

    def screenshot(self, filename: str | Path, scale: int = 1) -> np.ndarray:
        """Save the current window to an image file and return it as an array."""
        return self.plotter.screenshot(str(filename), scale=scale)

    def show(
        self, interactive: bool = True, screenshot: str | Path | None = None
    ) -> OrthoViewer:
        """
        Open the window (blocking while it is open when ``interactive``).

        A separate (native) window is closed for good when the user closes it (with
        its close button or the key ``q``), so it does not stay on the screen. The
        position of the cursor can still be read afterwards. Off-screen and notebook
        viewers stay open, to take screenshots, until :meth:`close` is called.
        """
        self._install_interaction()
        for actor in self._cross_actors:
            actor.SetVisibility(self._show_crosshair)

        plotter = self.plotter
        native = (
            interactive
            and not plotter.off_screen
            and not getattr(plotter, "notebook", False)
        )
        plotter.show(
            screenshot=str(screenshot) if screenshot else None,
            interactive=interactive,
            auto_close=native,
        )
        if native:
            self.close()
        return self

    def close(self) -> None:
        """Close the window and release its resources."""
        if getattr(self.plotter, "_closed", False):
            return
        self._tags = {}
        self.plotter.close()

    ################################################################################################
    # Mouse interaction
    ################################################################################################
    def _install_interaction(self) -> None:
        """Observe the interactor with priority over the camera style in the 2D views."""
        iren = getattr(self.plotter, "iren", None)
        vtk_iren = getattr(iren, "interactor", None)
        if vtk_iren is None or self._tags:
            return
        handlers = {
            "LeftButtonPressEvent": self._on_press,
            "MouseMoveEvent": self._on_move,
            "LeftButtonReleaseEvent": self._on_release,
            "MouseWheelForwardEvent": partial(self._on_wheel, 1),
            "MouseWheelBackwardEvent": partial(self._on_wheel, -1),
        }
        for event, handler in handlers.items():
            self._tags[event] = vtk_iren.AddObserver(
                event, partial(self._dispatch, event, handler), 10.0
            )

    def _view_of(self, renderer) -> int | None:
        for axis, ren in self._renderers.items():
            if axis in visutils.ORTHO_VIEW_NAMES and ren is renderer:
                return axis
        return None

    def _dispatch(self, event: str, handler, obj, _event) -> None:
        if handler(obj):
            cmd = obj.GetCommand(self._tags[event])
            if cmd is not None:
                cmd.SetAbortFlag(1)  # the camera style must not rotate the 2D views

    def _on_press(self, obj) -> bool:
        x, y = obj.GetEventPosition()
        axis = self._view_of(obj.FindPokedRenderer(x, y))
        if axis is None:
            return False
        self._drag_axis = axis
        self.pick(axis, x, y)
        return True

    def _on_move(self, obj) -> bool:
        if self._drag_axis is None:
            return False
        x, y = obj.GetEventPosition()
        self.pick(self._drag_axis, x, y)
        return True

    def _on_release(self, obj) -> bool:
        was_dragging = self._drag_axis is not None
        self._drag_axis = None
        return was_dragging

    def _on_wheel(self, step: int, obj) -> bool:
        x, y = obj.GetEventPosition()
        axis = self._view_of(obj.FindPokedRenderer(x, y))
        if axis is None:
            return False
        self._ijk[axis] = int(np.clip(self._ijk[axis] + step, 0, self._shape[axis] - 1))
        self._refresh()
        return True

    def pick(self, axis: int, x: float, y: float) -> None:
        """
        Move the cursor to the display position ``(x, y)`` (pixels) of the 2D view ``axis``.
        The coordinate along ``axis`` is unchanged.
        """
        ren = self._renderers[axis]
        ren.SetDisplayPoint(x, y, 0.0)
        ren.DisplayToWorld()
        w = np.array(ren.GetWorldPoint(), dtype=float)
        world = (
            w[:3] / w[3]
        )  # in-plane coordinates do not depend on depth (parallel projection)
        for a in visutils.ORTHO_PLANE_AXES[axis]:
            self._ijk[a] = int(
                np.clip(
                    np.rint((world[a] - self._origin[a]) / self._spacing[a]),
                    0,
                    self._shape[a] - 1,
                )
            )
        self._refresh()


####################################################################################################
def plot_volume(
    image=None,
    parcellation=None,
    color_table=None,
    *,
    show: bool = True,
    screenshot: str | Path | None = None,
    **kwargs,
) -> OrthoViewer:
    """
    Visualize an image, a parcellation, or both, in an orthogonal + 3D viewer.

    Parameters
    ----------
    image, parcellation, color_table
        See :class:`OrthoViewer`.
    show : bool, default True
        Open the window right away. With ``False`` the viewer is returned without showing it.
    screenshot : str or Path, optional
        Save a screenshot when the window is shown (use with ``off_screen=True`` to render
        without opening a window).
    **kwargs
        Any other :class:`OrthoViewer` option (``cmap``, ``clim``, ``parc_opacity``,
        ``radiological``, ``off_screen``...).

    Returns
    -------
    OrthoViewer

    Examples
    --------
    >>> from clabtoolkit.visualizationtools import plot_volume
    >>> plot_volume(image="T1w.nii.gz")  # image only
    >>> plot_volume(parcellation="aparc+aseg.nii.gz")  # parcellation only
    >>> plot_volume("T1w.nii.gz", "aparc+aseg.nii.gz", color_table="lut.tsv")  # both
    """
    viewer = OrthoViewer(image, parcellation, color_table, **kwargs)
    if show:
        viewer.show(
            screenshot=screenshot, interactive=not kwargs.get("off_screen", False)
        )
    elif screenshot is not None:
        viewer.screenshot(screenshot)
    return viewer


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############                             Useful functions                               ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
def create_carpet_plot(
    data: np.ndarray | cltparc.RegionTimeSeries,
    structure_names: list[str] = None,
    *,
    time_points: np.ndarray | None = None,
    tr: float | None = None,
    groups: dict[str, list[int]] | None = None,
    group_colors: list[str] | None = None,
    groups_title: str = None,
    fd_trace: np.ndarray | None = None,
    global_signal: np.ndarray | None = None,
    normalize_rows: bool = True,
    figsize: tuple[float, float] = (15, 10),
    cmap: str = "RdBu_r",
    unknown_color: str | np.ndarray | tuple = "#888888",
    center_colormap: bool = True,
    vmax: float | None = None,
    fd_threshold: float = 0.5,
    show_structure_names: bool = True,
    x_label: str = None,
    y_label: str = "Brain structures",
    title: str = "Carpet Plot",
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> dict:
    """Create a carpet plot for brain structure time series data.

    Parameters
    ----------
    data : np.ndarray, shape (n_structures, n_timepoints)
        Time series data for each brain structure.

    structure_names : list of str
        Names of the brain structures. Must have length ``data.shape[0]``. Defaults to generic names if not provided.

    time_points : np.ndarray, optional
        Explicit time-point values for the x-axis. When *None*, volume
        indices are used (scaled by *tr* if provided).

    tr : float, optional
        Repetition time in seconds. When provided and *time_points* is
        *None*, the x-axis is expressed in seconds.

    groups : dict[str, list[int | str]], optional
        Mapping from group name to a list of row indices (int) **or**
        substrings matched against *structure_names* (str), or a mix of
        both. Rows not covered by any group are collected into an
        "Unknown" group coloured by *unknown_color*. Example::

            groups = {
                "Cortex":     list(range(60)),
                "Subcortex":  list(range(60, 75)),
                "Cerebellum": ["Cereb", "Vermis"],
            }

    group_colors : list of str, optional
        Hex colour strings for each group in the order they appear in
        *groups*. Falls back to a built-in ten-colour palette.

    groups_title : str, optional
        Title for the groups colorbar. If *None*, defaults to "Groups".

    unknown_color : str, default ``"#888888"``
        Colour used for the automatic "Unknown" group that collects any
        rows not assigned to an explicit group.

    fd_trace : np.ndarray, optional
        Framewise displacement trace (length n_timepoints). When provided
        a motion panel is drawn above the carpet.

    global_signal : np.ndarray, optional
        Global signal trace (length n_timepoints). Overlaid on the top
        panel as a blue line (on a twin y-axis when *fd_trace* is also
        supplied).

    normalize_rows : bool, default True
        If *True*, each row is z-scored independently before plotting.

    figsize : tuple of float, default (15, 10)
        Figure size (width, height) in inches.

    cmap : str, default ``"RdBu_r"``
        Matplotlib colormap name.

    center_colormap : bool, default True
        If *True*, ``TwoSlopeNorm`` is used so zero maps to the midpoint.

    vmax : float, optional
        Colour scale maximum (absolute value). Derived from data when not
        provided.

    fd_threshold : float, default 0.5
        FD threshold in mm shown as a dashed reference line.

    show_structure_names : bool, default True
        Whether to display y-axis structure labels.

    x_label : str, optional
        Label for the x-axis. When *None*, it is set to ``"Time (s)"`` if *tr* is
        provided and to ``"Volume index"`` otherwise.

    y_label : str, default ``"Brain structures"``

    title : str, default ``"Carpet Plot"``
        Plot title.

    save_path : str or Path, optional
        Destination path for the figure.

    dpi : int, default 150
        Resolution used when *save_path* is given.

    Returns
    -------
    dict
        ``"fig"``       – ``matplotlib.figure.Figure``
        ``"ax_carpet"`` – main carpet ``Axes``
        ``"ax_top"``    – top panel ``Axes`` (*None* if not requested)
        ``"ax_strip"``  – *None* (kept for API stability)
        ``"im"``        – ``AxesImage`` returned by ``imshow``
        ``"cbar"``      – ``Colorbar`` object

        Examples
        --------
        >>> import numpy as np
        >>> from clabtoolkit.visualizationtools import create_carpet_plot
        >>> >>> # Generate synthetic data
        >>> n_structures = 100
        >>> n_timepoints = 200
        >>> data = np.random.randn(n_structures, n_timepoints)
        >>> structure_names = [f"Struct_{i}" for i in range(n_structures)]
        >>> >>> # Define groups
        >>> groups = {
        ...     "Group A": list(range(0, 50)),
        ...     "Group B": list(range(50, 80)),
        ...     "Group C": list(range(80, 100)),
        ... }
        >>> group_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        >>> >>> # Create carpet plot
        >>> result = create_carpet_plot(
        ...     data=data,
        ...     structure_names=structure_names,
        ...     groups=groups,
        ...     group_colors=group_colors,
        ...     normalize_rows=True,
        ...     figsize=(12, 8),
        ...     cmap="RdBu_r")

    """
    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    if isinstance(data, cltparc.RegionTimeSeries):
        structure_names = data.region_names
        data = data.data

    if structure_names is None:
        structure_names = cltmisc.create_names_from_indices(np.arange(data.shape[0]))

    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(
            f"data must be 2-D (n_structures × n_timepoints), got shape {data.shape}."
        )
    n_structures, n_timepoints = data.shape
    structure_names = list(structure_names)

    if len(structure_names) != n_structures:
        raise ValueError(
            f"len(structure_names) ({len(structure_names)}) must equal "
            f"data.shape[0] ({n_structures})."
        )

    for param_name, arr in [("fd_trace", fd_trace), ("global_signal", global_signal)]:
        if arr is not None and len(arr) != n_timepoints:
            raise ValueError(
                f"{param_name} length ({len(arr)}) must equal n_timepoints ({n_timepoints})."
            )

    # ------------------------------------------------------------------
    # Time axis
    # ------------------------------------------------------------------
    if time_points is None:
        if tr is not None:
            time_points = np.arange(1, n_timepoints + 1) * tr  # vol 0 → 1×TR
        else:
            time_points = np.arange(n_timepoints, dtype=float)
    time_points = np.asarray(time_points, dtype=float)
    if x_label is None:
        x_label = "Time (s)" if tr is not None else "Volume index"

    # ------------------------------------------------------------------
    # Groups: resolve indices, reorder rows, build sequential positions
    # ------------------------------------------------------------------
    # `_resolved` is an *ordered* list of dicts:
    #   { "name": str, "color": str, "rows": list[int] }
    # where "rows" gives the NEW (post-reorder) consecutive row positions.
    _resolved: list[dict] = []

    if groups is not None:
        _gcolors_base = group_colors or cltcol.create_distinguishable_colors(
            len(groups), output_format="hex", exclude_colors=unknown_color
        )
        # ---- Step 1: resolve each group's original indices ----
        covered: list[int] = []
        raw_groups: list[dict] = []  # name, color, original_ids

        # Track which original row indices have already been claimed so that
        # overlapping assignments are resolved in favour of the first group.
        already_claimed: set[int] = set()

        for gi, (gname, id_list) in enumerate(groups.items()):

            # ---- Normalise the value to a plain Python list ----
            if isinstance(id_list, str):
                # A bare string is treated as a single substring matcher
                id_list = [id_list]
            elif isinstance(id_list, np.ndarray):
                id_list = id_list.tolist()
            else:
                id_list = list(id_list)

            numbers = [
                int(x) for x in id_list if isinstance(x, (int, float, np.integer))
            ]
            strings = [x for x in id_list if isinstance(x, str)]

            # Match substrings against structure_names
            str_ids: list[int] = []
            for substr in strings:
                str_ids += [
                    i
                    for i, s in enumerate(structure_names)
                    if substr.lower() in s.lower()
                ]

            # Deduplicate within this group, then remove any rows already
            # claimed by an earlier group (first-seen wins).
            candidate_ids = sorted(set(numbers + str_ids))
            orig_ids = [i for i in candidate_ids if i not in already_claimed]
            already_claimed.update(orig_ids)
            covered.extend(orig_ids)

            color = _gcolors_base[gi % len(_gcolors_base)]
            raw_groups.append({"name": gname, "color": color, "orig_ids": orig_ids})

        # ---- Step 2: collect ungrouped rows ----
        ungrouped = sorted(set(range(n_structures)) - set(covered))
        if ungrouped:
            raw_groups.append(
                {"name": "Unknown", "color": unknown_color, "orig_ids": ungrouped}
            )

        # ---- Step 3: build the final row order & remap to new positions ----
        final_order: list[int] = []
        for grp in raw_groups:
            final_order.extend(grp["orig_ids"])

        # Reorder data and names NOW — before z-scoring and imshow
        data = data[final_order, :]
        structure_names = [structure_names[i] for i in final_order]
        n_structures = len(structure_names)

        # Map each group's original ids → new consecutive row positions.
        # Groups whose ids were entirely claimed by earlier groups are skipped
        # so they never appear in rectangles or the legend.
        orig_to_new = {orig: new for new, orig in enumerate(final_order)}
        for grp in raw_groups:
            if not grp["orig_ids"]:  # fully emptied by overlap deduplication
                continue
            new_rows = sorted(orig_to_new[i] for i in grp["orig_ids"])
            _resolved.append(
                {"name": grp["name"], "color": grp["color"], "rows": new_rows}
            )

    # ------------------------------------------------------------------
    # Per-row z-score normalisation  (after reordering!)
    # ------------------------------------------------------------------
    if normalize_rows:
        row_mean = data.mean(axis=1, keepdims=True)
        row_std = data.std(axis=1, keepdims=True)
        row_std[row_std == 0] = 1.0
        plot_data = (data - row_mean) / row_std
        cbar_label = "Z-score"
    else:
        plot_data = data.copy()
        cbar_label = "Signal intensity"

    # ------------------------------------------------------------------
    # Colour normalisation
    # ------------------------------------------------------------------
    if center_colormap:
        _vmax = float(vmax) if vmax is not None else float(np.abs(plot_data).max())

        # TwoSlopeNorm requires vmin < vcenter < vmax. A non positive limit happens
        # with constant data, with a single time point or when vmax=0 is supplied.
        if not np.isfinite(_vmax) or _vmax <= 0:
            _vmax = 1.0

        norm: Normalize = TwoSlopeNorm(vmin=-_vmax, vcenter=0.0, vmax=_vmax)
    else:
        norm = Normalize(
            vmin=float(plot_data.min()),
            vmax=float(vmax) if vmax is not None else float(plot_data.max()),
        )

    # ------------------------------------------------------------------
    # Figure layout
    # ------------------------------------------------------------------
    has_top = fd_trace is not None or global_signal is not None
    carpet_row = 1 if has_top else 0

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(
        2 if has_top else 1,
        1,
        figure=fig,
        height_ratios=[1, 5] if has_top else [1],
        hspace=0.04,
    )

    ax_carpet: plt.Axes = fig.add_subplot(gs[carpet_row, 0])
    ax_top: plt.Axes | None = (
        fig.add_subplot(gs[0, 0], sharex=ax_carpet) if has_top else None
    )

    # ------------------------------------------------------------------
    # Carpet panel
    # ------------------------------------------------------------------
    im = ax_carpet.imshow(
        plot_data,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )

    # X-axis
    n_xticks = min(10, n_timepoints)
    xtick_idx = np.linspace(0, n_timepoints - 1, n_xticks, dtype=int).tolist()
    ax_carpet.set_xticks(xtick_idx)
    ax_carpet.set_xticklabels(
        [
            f"{time_points[i]:.1f}" if tr is not None else f"{int(time_points[i])}"
            for i in xtick_idx
        ],
        fontsize=9,
    )
    ax_carpet.set_xlabel(x_label, fontsize=11)

    # Y-axis — plain black labels
    if show_structure_names:
        label_size = max(4, 8 - n_structures // 20)
        ax_carpet.set_yticks(range(n_structures))
        ax_carpet.set_yticklabels(structure_names, fontsize=label_size)
    else:
        ax_carpet.set_yticks([])

    ax_carpet.set_ylabel(y_label, fontsize=11)

    # Horizontal white dividers at group boundaries
    if _resolved:
        seen: set[float] = set()
        for grp in _resolved:
            if grp["rows"]:
                boundary = max(grp["rows"]) + 0.5
                if boundary not in seen and 0.0 < boundary < n_structures:
                    ax_carpet.axhline(boundary, color="white", lw=1.5, alpha=0.75)
                    seen.add(boundary)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax_carpet, fraction=0.02, pad=0.01, aspect=40)
    cbar.set_label(cbar_label, rotation=270, labelpad=14, fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Title on the topmost axes
    (ax_top if ax_top is not None else ax_carpet).set_title(
        title, fontsize=14, fontweight="bold", pad=6
    )

    # ------------------------------------------------------------------
    # Top panel (FD + global signal)
    # ------------------------------------------------------------------
    if ax_top is not None:
        t_axis = np.arange(n_timepoints)
        ax_gs_twin: plt.Axes | None = None

        if fd_trace is not None:
            fd_arr = np.asarray(fd_trace, dtype=float)
            ax_top.fill_between(
                t_axis, 0, fd_arr, color="#e15759", alpha=0.25, label="_nolegend_"
            )
            ax_top.plot(t_axis, fd_arr, color="#e15759", lw=0.9, label="FD")
            ax_top.axhline(
                fd_threshold,
                color="#e15759",
                lw=0.8,
                ls="--",
                alpha=0.9,
                label=f"FD = {fd_threshold} mm",
            )
            above = fd_arr > fd_threshold
            if above.any():
                ax_top.fill_between(
                    t_axis,
                    fd_arr,
                    fd_threshold,
                    where=above,
                    color="#e15759",
                    alpha=0.55,
                    label="_nolegend_",
                )
            ax_top.set_ylabel("FD (mm)", fontsize=9, color="#e15759")
            ax_top.tick_params(axis="y", labelcolor="#e15759", labelsize=8)

        if global_signal is not None:
            gs_arr = np.asarray(global_signal, dtype=float)
            ax_gs = ax_top.twinx() if fd_trace is not None else ax_top
            if fd_trace is not None:
                ax_gs_twin = ax_gs
            ax_gs.plot(t_axis, gs_arr, color="#4e79a7", lw=0.9, label="GS")
            ax_gs.set_ylabel("Global signal", fontsize=9, color="#4e79a7")
            ax_gs.tick_params(axis="y", labelcolor="#4e79a7", labelsize=8)

        handles, labels = ax_top.get_legend_handles_labels()
        if ax_gs_twin is not None:
            h2, l2 = ax_gs_twin.get_legend_handles_labels()
            handles += h2
            labels += l2
        if handles:
            ax_top.legend(
                handles,
                labels,
                loc="upper right",
                fontsize=8,
                framealpha=0.6,
                ncol=len(handles),
            )

        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.tick_params(axis="x", bottom=False)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.spines["top"].set_visible(False)

    # ------------------------------------------------------------------
    # Group colour rectangles — blended transform, no text, no overlap.
    # x is in axes coordinates (0 = left spine, width ≈ 1 % of plot).
    # y is in data coordinates (row indices).
    # ------------------------------------------------------------------
    if _resolved:
        strip_width = 0.010
        trans = blended_transform_factory(ax_carpet.transAxes, ax_carpet.transData)
        for grp in _resolved:
            rows = grp["rows"]
            if not rows:
                continue
            ymin = min(rows) - 0.5
            ymax = max(rows) + 0.5
            rect = mpatches.Rectangle(
                (0.0, ymin),
                strip_width,
                ymax - ymin,
                transform=trans,
                clip_on=False,
                facecolor=grp["color"],
                edgecolor="none",
                zorder=5,
            )
            ax_carpet.add_patch(rect)

    # ------------------------------------------------------------------
    # Bottom figure legend — no frame, anchored well below x-axis label
    # ------------------------------------------------------------------
    if _resolved:
        legend_patches = [
            mpatches.Patch(facecolor=grp["color"], label=grp["name"])
            for grp in _resolved
        ]
        n_cols = min(len(_resolved), 6)
        if groups_title is None:
            fig.legend(
                handles=legend_patches,
                loc="lower center",
                ncol=n_cols,
                fontsize=10,
                frameon=False,
                bbox_to_anchor=(0.5, 0.0),
                title_fontsize=10,
            )
        else:
            fig.legend(
                handles=legend_patches,
                loc="lower center",
                ncol=n_cols,
                fontsize=10,
                frameon=False,
                bbox_to_anchor=(0.5, 0.0),
                title=groups_title,
                title_fontsize=10,
            )

    # ------------------------------------------------------------------
    # Final layout — reserve bottom margin for the legend
    # ------------------------------------------------------------------
    # The group rectangles use a blended transform and are not compatible with
    # tight_layout, which is harmless here because the bottom margin is adjusted
    # afterwards, so the warning is silenced instead of being shown to the user.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*not compatible with tight_layout.*",
            category=UserWarning,
        )
        fig.tight_layout()

    if _resolved:
        n_legend_rows = max(1, len(_resolved) // 6 + (1 if len(_resolved) % 6 else 0))
        fig.subplots_adjust(bottom=0.08 + 0.04 * n_legend_rows)

    if save_path is not None:
        fig.savefig(Path(save_path), dpi=dpi, bbox_inches="tight")

    return {
        "fig": fig,
        "ax_carpet": ax_carpet,
        "ax_top": ax_top,
        "ax_strip": None,
        "im": im,
        "cbar": cbar,
    }
