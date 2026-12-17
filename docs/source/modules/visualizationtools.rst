visualizationtools module
=========================

The visualizationtools module provides publication-quality brain surface visualization with flexible layout configurations and advanced rendering capabilities.

Key Features
------------
- Multi-view brain surface visualization
- JSON-based view and layout configuration
- Named themes with persistent figure configuration
- Publication-ready figure generation
- Flexible colormap and colorbar support
- PyVista-powered 3D rendering
- Figures displayed in a window or a Jupyter notebook, or saved as images,
  vector graphics or interactive HTML files
- Carpet plots for time series data
- Interactive orthogonal viewer (axial, coronal, sagittal and 3D) for images and
  parcellations
- Scenes with image slices, cut surfaces and oblique camera directions, for cutaway
  figures

API reference
-------------

.. automodule:: clabtoolkit.visualizationtools
   :members:
   :undoc-members:
   :show-inheritance:

Main Classes
------------

BrainPlotter
~~~~~~~~~~~~
A comprehensive brain surface visualization tool using PyVista. Configuration is supplied through a JSON config file rather than an inline dictionary.

Plotting:
- ``plot()``: Render one or more objects with the requested views
- ``plot_hemispheres()``: Render left and right hemispheres side by side
- ``plot_scene()``: Render a configured scene of multiple objects (surfaces, tractograms, point clouds, image slices)

Display and output options shared by the three plotting methods:

- ``notebook``: display the figure inside a Jupyter notebook.
- ``save_path``: save the figure instead of displaying it. The format is chosen
  from the extension: ``.html``/``.htm`` exports an interactive HTML file,
  ``.svg``, ``.pdf``, ``.eps``, ``.ps`` or ``.tex`` a vector graphic, and any
  other extension (e.g. ``.png``) a screenshot.
- ``window_size``: figure size in pixels (width, height). By default notebook
  figures use PyVista's default window size (1024 x 768) so they fit in the cell
  output, while windows and saved figures use the size of the current monitor.
- ``non_blocking``: open the window in a separate thread so the terminal stays
  interactive.

Options of ``plot_scene`` only:

- ``views`` also accepts a camera direction: 3 numbers ``(dx, dy, dz)``, the
  direction from the objects toward the viewer in world axes (x right, y anterior,
  z superior), or a dictionary ``{"direction": ..., "up": ..., "zoom": ...,
  "title": ...}``. Named views and directions can be mixed in a list.
- ``transparent_background``: the background of a saved PNG is transparent.
- ``scale``: a saved image is rendered at ``window_size * scale`` pixels, with
  text and lines in proportion.

Views and Layouts:
- ``list_available_view_names()``: List the view names that can be requested
- ``list_available_layouts()``: List the available layouts
- ``get_layout_details()``: Inspect the layout used for a set of views

Configuration and Themes:
- ``get_figure_config()``: Retrieve the current figure configuration
- ``update_figure_config()``: Update the figure configuration
- ``list_figure_config_options()``: List the configurable options
- ``reset_figure_config()``: Restore the default figure configuration
- ``list_available_themes()``: List the available themes
- ``apply_theme()``: Apply a named theme
- ``preview_theme()``: Preview a theme before applying it
- ``save_config()``: Persist the current configuration

Main Functions
--------------
- ``create_carpet_plot()``: Create a carpet plot from time series data

Common Usage Examples
---------------------

Basic surface visualization::

    import clabtoolkit.surfacetools as cltsurf
    from clabtoolkit.visualizationtools import BrainPlotter

    # Load a surface and attach a scalar overlay
    surf_lh = cltsurf.Surface("/path/to/lh.pial")
    surf_lh.load_scalar_maps("/path/to/lh.thickness", maps_names="Thickness")

    # Render it through the plotter
    plotter = BrainPlotter()
    plotter.plot(
        objs2plot=surf_lh,
        hemi_id="lh",
        views="lateral",
        map_names=["Thickness"],
        colormaps="viridis",
        colorbar=True
    )

.. note::
   For a single surface, ``Surface.plot()`` in :doc:`surfacetools` is the shorter
   route. ``BrainPlotter`` is intended for multi-object and multi-view scenes.

Multi-view layouts::

    # Discover what views and layouts are available
    plotter.list_available_view_names()
    plotter.list_available_layouts()

    # Render several views at once
    plotter.plot(
        objs2plot=surf_lh,
        views=["lateral", "medial", "dorsal"],
        views_orientation="horizontal",
        map_names=["Thickness"]
    )

Both hemispheres together::

    surf_rh = cltsurf.Surface("/path/to/rh.pial")
    surf_rh.load_scalar_maps("/path/to/rh.thickness", maps_names="Thickness")

    plotter.plot_hemispheres(
        obj_rh=surf_rh,
        obj_lh=surf_lh,
        map_name="Thickness",
        views="lateral",
        colormap="viridis",
        colorbar=True,
        colorbar_title="Thickness (mm)"
    )

Themes and configuration::

    # A custom configuration is supplied as a JSON file
    plotter = BrainPlotter(config_file="/path/to/view_config.json")

    # Inspect and apply themes
    plotter.list_available_themes()
    plotter.preview_theme("dark")
    plotter.apply_theme("dark", auto_save=True)

    # Inspect and change the figure configuration
    plotter.list_figure_config_options()
    plotter.update_figure_config(auto_save=True)
    plotter.reset_figure_config()

Notebooks and figure size::

    # Inside a Jupyter notebook the figure fits the cell output (1024 x 768)
    plotter.plot(objs2plot=surf_lh, views="lateral", notebook=True)

    # Choose another size, e.g. a wide figure for two hemispheres
    plotter.plot_hemispheres(
        obj_rh=surf_rh, obj_lh=surf_lh, views="lateral",
        notebook=True, window_size=(1200, 500)
    )

    # window_size also sets the resolution of saved figures
    plotter.plot(objs2plot=surf_lh, views="lateral",
                 save_path="/path/to/figure.png", window_size=(1600, 1200))

Publication-ready figures::

    # Render a scene and write it straight to disk
    plotter.plot_scene(
        scene_objects=[surf_lh, surf_rh],
        views=["lateral", "medial"],
        colorbar=True,
        colorbar_position="right",
        save_path="/path/to/publication_figure.png"
    )

Image slices and oblique views (a cutaway figure; see the ``volumetools`` module for
the recipe)::

    at, remove = (0, 10, 20), "LAS"
    scene = vol.cutaway(at, remove) + [
        vol.get_outline_surface(name).clip(at, remove) for name in vol.list_outlines()
    ]
    plotter.plot_scene(
        scene,
        views=["dorsal", {"direction": (-1, 1, 0.8), "title": "Into the notch"}],
        colorbar=False,
        save_path="/path/to/cutaway.png",
        window_size=(1200, 600),
        scale=2,
        transparent_background=True,
    )

Carpet plots::

    from clabtoolkit.visualizationtools import create_carpet_plot

    # Visualize regionwise time series as a carpet plot
    create_carpet_plot(data=timeseries_array, structure_names=region_names)

Orthogonal viewer of images and parcellations::

    from clabtoolkit.visualizationtools import plot_volume

    # Only a parcellation, with the colors of its color table (2x2 layout with the 3D view)
    plot_volume(parcellation="aparc+aseg.nii.gz", color_table="lut.tsv", notebook=False)

    # A parcellation over an image, with the three views in a row (without the 3D view)
    plot_volume(image="T1w.nii.gz", parcellation="aparc+aseg.nii.gz", view3d=False, notebook=False)

    # Save the figure without opening a window
    viewer = plot_volume(image="T1w.nii.gz", show=False, off_screen=True)
    viewer.set_cursor((10.0, -20.0, 15.0))  # world coordinates (mm)
    viewer.screenshot("ortho.png")
    viewer.close()

Surfaces on the image, as outlines that follow the slices (see the ``volumetools`` module for colors,
widths and masks)::

    from clabtoolkit.visualizationtools import OrthoViewer

    # FreeSurfer surfaces are in tkRAS space; a .mgz image knows the shift to the scanner space
    OrthoViewer("mri/T1.mgz", surfaces=["surf/lh.pial", "surf/lh.white"],
                surface_space="tkras").show()

    # On a NIfTI image, the c_ras comes from the header of the surface files; give it
    # (a talairach.lta file or its 3 values) when they do not record it
    OrthoViewer("flash5.nii.gz", surfaces={"inner skull": "bem/inner_skull.surf"},
                surface_space="tkras", surface_cras="mri/transforms/talairach.lta").show()

In a separate window (``notebook=False``) a click or a drag in a view moves the cursor, the mouse
wheel changes the slice, the key ``l`` hides the parcellation, ``h`` the crosshair and ``o`` the outlines. The same
viewer is available from a parcellation object with ``Parcellation.plot``.
