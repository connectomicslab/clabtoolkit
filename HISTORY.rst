=======
History
=======

Unreleased
----------

* New ``volumetools`` module, with the ``Volume`` and ``ImageSlice`` classes. A ``Volume`` is a 3D image (file, nibabel image, or array with its affine) kept on its own grid: ``sample`` returns its values at world positions (mm) with linear interpolation, so oblique images are handled exactly. A volume carries **outlines**, surfaces whose intersection with each slice is drawn as a line (``add_outline``, ``list_outlines``, ``get_outline``, ``remove_outline``), and a **mask** limiting the slices to the inside of a closed surface or of a binary image (``set_mask``, ``clear_mask``). Both are stored as surfaces and evaluated on each slice, never rasterized into voxels, so the outlines keep the precision of the surfaces. A surface is a ``Surface``, a surface file, a PyVista mesh or a ``(vertices, faces)`` pair; it is copied, so the object given is never modified. With ``space="tkras"``, FreeSurfer surfaces (pial, white, BEM ``*.surf``) are shifted to the scanner space of the image with ``Surface.apply_cras``, from ``cras`` (a ``talairach.lta`` file, the 3 c_ras values or a 4x4 matrix), else from the header of the image for FreeSurfer images (.mgz/.mgh), else from the header of the surface file, which FreeSurfer surfaces usually carry (the new ``freesurfer_cras`` function reads it). Two warnings catch surfaces in the wrong space: a FreeSurfer surface file whose header records a non-zero c_ras, given with ``space="scanner"``, and a surface lying mostly outside the image. The first matters most: a typical c_ras of 2 to 4 cm keeps a brain inside the image, while ruining a quality check. A mask surface with holes raises a ``ValueError`` (it does not enclose a region: fill its holes or give a binary image), and one with faces pointing inward is flipped with a warning. ``get_slice`` extracts an axial, coronal or sagittal slice at a position in mm, optionally limited to a box (``region``), as an ``ImageSlice``: a plane with the image values (``"intensity"`` point data), cut to the mask, with the intersection of each outline. The module has a documentation page
* ``OrthoViewer`` (and ``plot_volume``) draws surfaces as outlines: their intersection with the slice of each 2D view, and with the planes of the 3D view, updated when the cursor moves, with a legend of their names in their colors. The surfaces are given with the new ``surfaces`` argument (one surface, a list, or a dictionary ``{name: surface}``), with ``surface_space`` and ``surface_cras`` for FreeSurfer surfaces in tkRAS space, or come with a ``Volume`` given as ``image`` (for chosen colors and line widths); ``surfaces_3d=True`` also draws the whole surfaces, semi-transparent, in the 3D view. The key ``o`` and the new ``toggle_outlines`` method show or hide the outlines, and the ``outlines`` property lists them. Only the views whose slice moved are recomputed: with the pial and white surfaces of both hemispheres of a FreeSurfer subject, a move of the cursor takes a few tens of milliseconds. A ``Volume`` given to the viewer is not modified
* New ``Surface.clip`` method in ``surfacetools``: cuts away the part of a surface lying beyond a point ``at`` (mm), along one to three axes, for cutaway figures. The removed part is given by letters relative to ``at``: R/L along x, A/P along y and S/I along z, case-insensitive and at most one per axis, so ``"S"`` removes everything above ``at``, ``"AS"`` the anterior-superior quarter and ``"LAS"`` the left-anterior-superior octant. The surface is copied (``inplace=True`` cuts it instead) and its maps and color tables are kept; the vertices created on the cut take the values of continuous maps by interpolation, and those of integer maps, such as the labels of an annotation, from the nearest original vertex, so no label is invented between two regions. The result is an open surface. The new module functions ``parse_remove`` (the letters as axes and sides) and ``cut_box`` (the removed box within given bounds) are shared with ``Volume.cutaway``; invalid letters raise a ``ValueError``
* New ``Volume.cutaway`` and ``Volume.get_outline_surface`` methods in ``volumetools``. ``cutaway(at, remove)`` returns the slices on the faces of the cut that ``Surface.clip`` makes with the same ``at`` and ``remove``: one ``ImageSlice`` per letter, in the order of the letters, each limited to the part of its plane that borders the removed box (a whole slice for ``"S"``, half slices for ``"AS"``, quarter slices for ``"LAS"``), with the mask and the outlines of the volume (``mask`` and ``outlines`` choose them). An ``at`` outside the image along a cut axis raises a ``ValueError``. ``get_outline_surface(name)`` returns an outline as a ``Surface`` in the space of the image, colored with the color of the outline, so the surfaces cut with ``clip`` meet the slices and their rims exactly. The cutaway figures (top of the head removed, an octant, a stepped cut) have a section in the documentation page of ``volumetools``
* ``BrainPlotter.plot_scene`` draws image slices (``ImageSlice`` objects, from ``Volume.get_slice`` or ``Volume.cutaway``) with the other objects of a scene: the plane in gray levels between the display limits of the volume, without lighting so the image does not darken with the viewing angle, and its outlines as tubes in their colors, whose radius is set by ``outline_radius_scale`` in the new ``slices`` section of ``config/viz_views.json``. The colormap and limits can be changed with ``scene_config`` (map ``"intensity"``), and the slice given is not modified. A slice left empty by the mask is skipped
* ``BrainPlotter.plot_scene`` accepts camera directions in ``views``, for oblique views such as a view into the notch of a cutaway: 3 numbers ``(dx, dy, dz)``, the direction from the objects toward the viewer in world axes (x right, y anterior, z superior), or a dictionary with a ``"direction"`` and optionally ``"up"`` (superior by default, anterior for a view from above or below), ``"zoom"`` and ``"title"``. A list can mix named views and directions; the named views come first. The camera is centered on the objects of the subplot and frames them. Invalid directions (not 3 numbers, zero, ``up`` parallel to the direction) raise a ``ValueError``. Named views are unchanged
* ``BrainPlotter.plot_scene`` has two new options for saved images, for figures ready to print: ``transparent_background=True`` gives the background pixels of a PNG an alpha of 0, and ``scale`` renders the image at ``window_size * scale`` pixels with text and lines in proportion (``window_size=(1200, 1200), scale=2`` gives 2400 x 2400 pixels). ``scale`` must be a positive integer, and an option given for a figure that is displayed or saved as HTML or vector graphics is ignored with a warning. The defaults give the same image as before. ``visualization_utils.finalize_plot`` passes them to the screenshot, and the new ``is_raster_path`` tells which paths it saves as raster images

0.7.0 (2026-12-17)
------------------

* **Breaking:** ``Surface.get_volume`` is renamed ``Surface.get_enclosed_volume`` (``surfacetools``), with no alias for the old name. Code that calls ``get_volume`` must use the new name. It returns the volume enclosed by the mesh and, with ``signed=True``, the signed volume, which is positive when the faces point outwards
* Fixed the order of the inverse ANTs transforms in ``apply_multi_transf`` (``imagetools``) and ``abased_parcellation`` (``segmentationtools``). The inverse of ``-t warp -t affine`` must undo the affine first, but the inverse warp was applied before the inverted affine; both now pass ``-t [affine,1] -t iwarp``. The new ``get_ants_transform_files`` function of ``imagetools`` returns the affine, warp and inverse warp files of a registration, and falls back to the ``desc-rigid`` affine when only that one exists
* New ``apply_ants_transforms_to_points`` function in ``pointstools``: moves scanner RAS coordinates with the transforms of an ANTs registration, in the same direction as an image would move with the same ``invert`` value
* ``write_luttable`` (``colorstools``) now writes the header lines. They were reset to an empty list, so neither the header lines loaded with the color table nor the default timestamp header were ever written. The new ``headerlines`` argument gives them; otherwise the ``headerlines`` entry of the table is used, and otherwise a timestamp header is written. Header lines without a leading ``#`` are commented out, since ``read_luttable`` strips it
* ``Surface`` keeps the volume geometry of FreeSurfer surface files: it is read into ``volume_info`` and written back by ``export_to_freesurfer``, so FreeSurfer tools can place an exported surface in scanner space
* New ``Surface.get_edge_graph`` method: a symmetric sparse (CSR) graph of the mesh edges, weighted by their length (``weighted=True``, the default), built with ``edges_to_csr`` from ``networktools``. Zero-length edges keep a tiny positive weight and isolated vertices stay as nodes
* ``Surface.compute_normals`` has a new ``outward`` argument that flips the normals of a mesh whose faces point inwards. Vertices without faces now get a zero normal instead of a division by zero
* New ``Surface.get_map`` method: returns the vertex-wise values of a stored map, as an independent copy (``copy=True``, the default) or as the array the mesh holds
* New ``Surface.copy_maps`` method: copies vertex-wise maps, and their color tables, from another surface with the same vertices (for example from the pial to the white surface). Existing maps are kept unless ``overwrite=True``
* New ``Surface.map_to_annotation`` method: builds an ``AnnotParcellation`` from a labelled map of the surface
* ``Surface.load_scalar_maps`` reads ``.mgh`` and ``.mgz`` maps, which ``export_map`` already wrote. ``export_map`` now writes the number of faces in the FreeSurfer morphometry header and the name of the overlay in the GIFTI metadata, and its docstring describes what it does: only ``.annot`` is appended, for parcellations; for maps the extension picks the format, and any other extension (or none) gives the FreeSurfer binary morphometry format
* ``AnnotParcellation`` (``freesurfertools``) can be built from data instead of a file: ``codes`` (the vertex-wise values), ``regtable``, and optionally ``regnames`` and ``hemi`` are an alternative to ``parc_file``. Colors between 0 and 1 are rescaled to 0-255, names are generated when missing, and inconsistent inputs raise an error
* ``AnnotParcellation.correct_vertexwise_parcellation`` now fills the vertices it relabels to 0 even when no cortex label is given: every unlabelled vertex of the surface is filled, and the cortex label, when given, only limits which vertices are filled. The new ``fill`` argument (default ``True``) set to ``False`` leaves the removed vertices at 0. ``fill_parcellation`` accepts ``label_file=None`` to fill the whole surface
* ``Parcellation.get_info`` reports more problems: the regions and label range of the volume, the color table entries dropped when it was loaded, ctx/wm pairs without voxels, and ``-lh-``/``-rh-`` structures without their pair. The new ``Parcellation.check_parcellation`` method checks the color table lists, repeated names and codes, volume codes without a color table entry, and that every ``wm-<hemi>-X`` region has a ``ctx-<hemi>-X`` region whose code plus the offset (3000 by default) is its code. The printed report is wider and wraps lists instead of truncating them
* ``stats_from_vector`` (``morphometrytools``) leaves out NaN values. A single NaN vertex (for example one sampled outside the field of view of an image) turned the statistics of its whole region into NaN; an all-NaN input is now treated as an empty one
* ``Connectome.load_csv`` (``connectivitytools``) detects the separator from the first data line (tab, comma, semicolon or whitespace), or takes it from the new ``delimiter`` argument; it always split on commas, so tab-separated files failed to load. ``Connectome(path)`` reads ``.csv``, ``.tsv`` and ``.txt`` files as text matrices instead of reading every file as HDF5
* ``Connectome.plot_matrix`` centers diverging colormaps at 0: with a diverging colormap the color limits are now symmetric around 0, so 0 takes the middle color. The new ``center_zero`` argument forces or disables this
* New ``scripts/verify_stock_install.sh``: builds the package from ``HEAD`` or a tag (or downloads a version from PyPI with ``--pypi``) and tests it as a user gets it: installed non-editable into a private virtual environment in a temporary folder, outside the repository. ``--cold`` installs the dependencies from scratch. The script is not part of the source distribution
* The ``examples-surfacetools-methods`` notebook has new sections on ``export_to_gifti``, ``export_annotation``, ``export_map``, ``get_manifold_edges``, ``get_map``, ``get_enclosed_volume`` and ``get_edge_graph``
* ``OrthoViewer`` moves its cursor about 80 times faster on reoriented images, such as FreeSurfer (LIA) images: 3 ms instead of 228 ms per move for a 256 x 256 x 256 T1 image and its parcellation. Reorienting to RAS gives a view of the volume with negative strides, and ``np.take``, used to extract each slice, copied the whole volume before taking the slice; the slices are now extracted with plain indexing. The displayed slices are unchanged
* Added the DOI of version 0.6.4 to ``CITATION.cff``
* The continuous integration now installs the ``dashboard`` extra (``streamlit`` and ``plotly``), so the tests of the morphometry dashboard run: they were skipped, and its 409 lines counted as untested in the coverage report
* The environment files now install everything the optional dependencies of ``pyproject.toml`` need. The morphometry dashboard could not run from them: ``plotly`` was missing from ``environment.yaml`` and ``environment-mac.yaml``, and ``streamlit`` from ``environment-mac.yaml``. Both are also in ``requirements.txt`` now, in a section of their own (``pip install "clabtoolkit[dashboard]"`` installs them). The test (``pytest-cov``, ``pytest-xdist``) and development tools (``black``, ``mypy``, ``pre-commit``, ``tox``, ``termcolor``, and ``ruff`` on Mac) were added to both environment files as well

0.6.4 (2026-12-01)
------------------

* New ``FreeSurferSubject.create_mid_surface`` method: creates a surface between the white and pial surfaces of each hemisphere (``hemi``, both by default), with each vertex at ``(1 - fraction) * white + fraction * pial`` (``fraction`` 0.5 by default, the midthickness). It is saved as ``surf/<hemi>.<surf_name>`` (``mid`` by default) with the volume geometry header of the white surface, so it stays aligned with the volumes of the subject, and added to ``fs_files``. An existing file is kept unless ``overwrite=True``; an invalid ``hemi`` or ``fraction``, or white and pial surfaces with different topologies, raise a ``ValueError``, and a missing white or pial surface a ``FileNotFoundError``. ``get_hemi_dicts`` now also looks for ``surf/<hemi>.mid``, so the mid surface is in ``fs_files["surf"][<hemi>]["mesh"]["mid"]`` (an empty string when it does not exist) and counts in ``fs_files_count["surf"]``
* ``FreeSurferSubject.surf2vol`` with ``bool_mixwm=True`` no longer fails on a new volume with ``FileExistsError: Output file already exists: <volume>.lut``. The mixed white matter step saved the volume again with ``Parcellation.save_parcellation``, which also wrote a ``.lut`` with placeholder names (``auto-roi-*``); the export of the real color table then refused to replace it when ``overwrite=False`` (the default), so the call failed and left the volume with the placeholder ``.lut``. That step now saves only the image (``lut_type=None``), and the color tables are written from the annotation as without ``bool_mixwm``
* New ``Parcellation.correct_wm_labels`` method: restores the Chimera rule by which the cortical white matter region ``wm-<hemi>-X`` has the code of the cortical region ``ctx-<hemi>-X`` plus 3000. ``hemi`` is ``"lh"`` (the default), ``"rh"`` or a list of both. The white matter regions with a wrong code are relabeled, in one pass from the original codes so that codes shifted onto each other do not cascade, and keep their names, colors and opacities; the regions that already follow the rule are not changed. ``offset``, ``ctx_prefix`` and ``wm_prefix`` change the offset and the name prefixes. Repeated names, or a corrected code already used by a region that keeps its code, raise a ``ValueError`` before anything is changed, and the white matter regions without a cortical region of the same name keep their code with a warning. In the parcellations of a cohort whose left white matter codes were shifted, the method gives the same volumes as the corrected ones. The method has a section in the ``examples-parcellationtools-methods`` notebook
* New ``Parcellation.relabel_by_colortable`` method: gives the regions of the parcellation the codes of a reference color table, matched by name. For each name of the reference, the region with the same name is looked up and, if its code is different, its voxels are relabeled with the code of the reference; the index, name, color and opacity of the matched regions become the ones of the reference. The reference can be in any format read by ``ColorTableLoader`` (FreeSurfer LUT, TSV or a dictionary), another ``Parcellation`` or a ``ColorTableLoader``, and its entries with the code 0 are ignored. All voxels are relabeled in one pass from the original codes, so swapped codes do not cascade. The regions without a match keep their code, name, color and opacity (``keep_unmatched=True``, the default), or are moved to a new code above the largest one in use, with a warning, when a matched region takes their code; with ``keep_unmatched=False`` they are removed. ``bool_case`` makes the matching case-sensitive (the default) and ``verbose`` prints the relabeled regions and the number of unmatched regions, with the first 10 names. Repeated names in the reference raise a ``ValueError``, and regions with the same name are merged with a warning. On the sample Chimera parcellation and ``FreeSurferColorLUT.txt``, the 136 regions with FreeSurfer names get their FreeSurfer codes and the other 88 keep theirs. The method has a section in the ``examples-parcellationtools-methods`` notebook
* ``spams2maxprob`` (``imagetools``) no longer leaves out the first volume (index 0) of ``vol_indexes``: the indices were cleaned with ``build_indices``, which removes zeros by default, so the first volume was never read and its voxels went to the selected volume with the next highest probability. In the SUIT cerebellar atlas this dropped the left lobules I-IV, whose voxels were labeled as lobule V
* ``spams2maxprob`` (``imagetools``) can name and color the regions of the maximum probability image: ``lut_table`` is a color table of the SPAM image in any format read by ``ColorTableLoader`` (FreeSurfer LUT, TSV or a dictionary), with one entry per volume in volume order, and a color table with those names, colors and opacities is written for the image. The indices of the table are ignored: volume ``i`` (0-based) gets the index ``i + 1``, its label in the image, and with ``vol_indexes`` only the selected volumes are written. ``ctab_format`` sets the format of the output table (``lut``, ``tsv``, ``fsl`` or ``nilearn``) and ``out_ctab`` its path; by default it is saved next to ``maxp_name`` with the same base name (``.tsv`` for ``tsv`` and ``nilearn``, ``.lut`` otherwise). A table whose number of entries differs from the number of volumes, or an unsupported format, raises a ``ValueError`` before the volumes are read
* ``spams2maxprob`` (``imagetools``) has a new ``overwrite`` option (False by default, as in the other functions of the module): an existing maximum probability image (``maxp_name``) or output color table raises a ``FileExistsError`` before the volumes are read, and nothing is written. The function used to replace them, so calls that write to an existing file need ``overwrite=True``; the call of the ``examples-imagetools-methods`` notebook has it
* ``region_growing`` (``imagetools``) accepts masks of any type, where any non-zero value is part of the mask: a float mask, such as the output of ``get_fdata``, raised a ``TypeError``. The labels now grow from the labeled voxels one layer at a time: each iteration labels at once all the unlabeled voxels of the mask with at least ``min_neighbors`` labeled neighbors, from the labels before the iteration, so the labels grow at the same speed in every direction. Before, the voxels were labeled one by one in scan order, so a label could cross several voxels in one iteration and the labels met first spread further. Each voxel gets the most frequent label among its labeled neighbors, then the label of the closest neighbor (face, edge, corner) and then the smallest label. ``min_neighbors`` is now 1 by default instead of 6, so every voxel of the mask connected to a labeled voxel is labeled (thin structures were left unlabeled), and the labeled neighbors are counted in the chosen ``neighborhood`` instead of always in the 26-neighborhood. A mask with a different shape or a ``min_neighbors`` out of range raises a ``ValueError``, the voxels that cannot be labeled raise a warning, and the output keeps the type of the parcellation. The work is restricted to the bounding box of the mask and done on whole arrays instead of voxel by voxel: on a 256 x 392 x 416 cerebellar parcellation it took 1.8 s instead of 38 s
* New ``FreeSurferSubject.surf2vol_from_files`` method in ``freesurfertools``: converts a surface parcellation given as files, one per hemisphere (``hemi_parcs``, left then right), to a volumetric parcellation, so the annotations do not need to be in the label folder of the subject. The files can be in any format read by ``AnnotParcellation`` (.annot, GIFTI or .gcs); they are saved temporarily in the label folder of the subject as ``lh.temp_atlas.annot`` and ``rh.temp_atlas.annot`` and converted with ``surf2vol``, with the same options (``gm_grow``, ``color_table``, ``bool_native``, ``bool_mixwm``, containers, ``overwrite``). The path of the volume is returned and the temporary annotations are removed once the volume exists. A ``hemi_parcs`` that is not a list of two files raises a ``ValueError`` and a missing file a ``FileNotFoundError``. The method is listed in the documentation page of the module
* Saving a figure as HTML (``save_path`` ending in ``.html`` or ``.htm``) no longer shows the ``PyVistaDeprecationWarning`` of ``Plotter.export_html``, deprecated in PyVista 0.49. The new ``export_html`` function of ``visualization_utils`` uses ``plotter.trame.export_html`` (from ``trame-pyvista``, installed with ``pyvista[jupyter]``) when it is available and ``Plotter.export_html`` with older PyVista versions, and writes the file to the path as given (the trame exporter would change ``.htm`` to ``.html``)
* ``Parcellation.add_parcellation`` no longer deep-copies each parcellation to add, including its whole volume, and selects its voxels with a boolean mask instead of the three coordinate arrays of ``np.where``. The parcellations passed in are still left unchanged
* ``Parcellation.rearrange`` relabels the volume in a single pass over the non-zero voxels instead of comparing the whole volume with each label in turn, which was slow for parcellations with many regions on high-resolution grids. The result is unchanged
* The ``Parcellation`` methods that look for the labels present in the volume (``adjust_values``, ``harmonize``, ``parc_range``, ``keep_by_code``, ``remove_by_code`` and others) now sort only the non-zero voxels instead of the whole volume, which is faster and uses less memory for sparse parcellations. The labels found are the same
* ``Parcellation`` loads a label file as int32 without first building a float64 copy of the whole volume when the file has no intensity scaling. The values are the same; scaled images are read as before
* ``crop_image_from_mask`` (``imagetools``) computes the bounding box from the mask and reads and masks only that block of the image, instead of masking the whole image in float64 before cropping. ``cropped_to_native`` no longer reads the voxels of the native image (only its shape and affine are used), keeps the stored type of the cropped data instead of converting it to float64, and fills 4D images one volume at a time
* ``spams2maxprob`` (``imagetools``) reads the probability maps one volume at a time and keeps a running maximum, instead of loading the whole 4D image in float64 with several full-size temporaries. On high-resolution images this needed several GB (11.4 GB for the array alone of a 34-volume atlas on a 0.6 mm grid) and could run out of memory; the peak is now a few 3D volumes. The result is unchanged, and ``vol_indexes`` outside the range of volumes raise an ``IndexError``
* New ``AnnotParcellation.replace_color`` method in ``freesurfertools``: replaces the color of a region given by its name. The new color (a hex string or RGB values) is written in the row of the region in ``regtable``, its code in the fifth column is computed from it (R + G * 256 + B * 65536), and the vertices of the region are relabeled with the new code. A color already used by another region, or whose code some vertices outside the color table already have (such as 0 on the medial wall), raises an error. The annotation is modified in place and returned, and the arrays are copied so that arrays shared with other objects are not changed. The method has a section in the ``examples-freesurfertools-methods`` notebook and in the documentation page of the module
* New ``AnnotParcellation.group_by_names`` method in ``freesurfertools``: groups the regions of an annotation by name substrings into a coarser parcellation, as ``Parcellation.group_by_names`` does for volumes. ``group_dict`` gives the substrings (``names``) and, optionally, the ``color`` of each group; the missing colors are generated distinct from the others. The vertices are relabeled from the original codes, the groups come first in the color table and the ungrouped regions are kept with their name, color and code (``keep_ungrouped=True``, the default) or left unlabeled (``keep_ungrouped=False``). ``bool_case`` makes the matching case-sensitive. Since FreeSurfer identifies regions by their packed RGB value, two groups (or a group and a kept region) with the same color raise an error, as does a region matched by two groups; a group that matches no region is skipped with a warning. The annotation is modified in place and returned. The method has a section in the ``examples-freesurfertools-methods`` notebook and in the documentation page of the module
* New ``copy_files_by_suffix`` function in ``misctools``: copies the files whose name ends with one of the given suffixes from a folder to another, keeping the relative folder structure. ``ids`` keeps only the files whose path contains one of the IDs (one ID, a comma-separated string, a list or a text file, read with ``get_fullids2process``), matched as whole tokens so ``sub-01`` does not select ``sub-010``. The files that already exist in the destination are skipped unless ``overwrite=True``, ``simulate=True`` returns what would be copied without copying anything, and the destination is not searched when it is inside the source folder. A progress bar and a summary show the copied, skipped and failed files and the IDs without files. The function has a section in the ``examples-misctools-methods`` notebook and in the documentation page of the module
* New ``Parcellation.plot`` method: shows the parcellation in the orthogonal viewer of ``visualizationtools`` with the colors of its color table, alone or over an image (``image``). ``view3d=False`` gives the three views in a row without the 3D view, and ``save_path`` renders the figure off-screen and saves it instead of opening a window
* New ``OrthoViewer`` class and ``plot_volume`` function in ``visualizationtools``: an interactive orthogonal viewer (axial, coronal, sagittal and 3D panels) for an image, a parcellation or both, based on PyVista. The volumes are shown in world coordinates, so a parcellation on a different grid is resampled onto the image, and the colors come from the color table of the parcellation (or are generated). A click or drag in a 2D view moves the cursor, the mouse wheel changes the slice, ``l`` hides the parcellation and ``h`` the crosshair; the viewer also works off-screen to save screenshots. ``view3d=False`` shows only the three 2D views, in a row (1x3), instead of the 2x2 grid with the 3D view. A separate window (``notebook=False``) is closed for good when the user closes it, and the position of the cursor can still be read afterwards. A ``Parcellation`` object given as the image, or a single volume given with a color table, is taken as the parcellation. Its helper functions (``ortho_*``) are in ``visualization_utils``, and the ``examples-visualizationtools-methods`` notebook has a section with examples on the sample parcellation
* New ``remove_bids_folder`` function in ``bidstools``: removes subjects, sessions or acquisitions from the derivatives of a BIDs dataset and, with ``only_derivatives=False``, from the raw data too. ``full_ids`` is one identifier, a list or a text file (``sub-01``, ``sub-01_ses-02`` or ``sub-01_ses-02_acq-3T_run-01``), and the files and folders removed are the ones that have all its entities, in their own name or in the ``sub-*`` and ``ses-*`` folders that contain them. Both layouts of the derivatives are handled (``<pipeline>/sub-01/ses-02/...`` and folders named with the identifier, as in FreeSurfer), ``deriv_folders`` selects the pipelines, the folders left empty are removed and symbolic links are not followed. The folders of the subject or session that were already empty (such as an ``anat`` folder that a pipeline created without writing its results) are removed as well. ``simulate=True`` returns what would be removed without removing anything, ``n_jobs`` searches the identifiers and removes the files and folders in several threads, and progress bars show both steps. The function has a section in the ``examples-bidstools-methods`` notebook and in the documentation page of the module
* ``generate_image_selection_webpage`` (``qcqatools``) has a new ``images`` input to build the page from chosen images instead of searching a folder: one image, a list of images, or a text file with one path per line (empty lines and lines starting with ``#`` are ignored). The images can be in different folders and in any format a browser shows (PNG, JPG, GIF, WebP, SVG, BMP); paths that do not exist are reported and left out. ``root_directory`` is now optional when ``images`` is given (the folder common to the images is used). The images are now linked with paths relative to the folder of the page, so they are also shown when ``output_html`` is outside the root directory, and special characters in the paths are encoded. Each image of the page can now be rated as pass, doubtful or fail, with a comment (``rating=True``, the default): the ratings are kept in the browser, the keyboard can be used (``j``/``k`` for the next and previous image, ``p``/``d``/``f`` to rate the image in view) and a button downloads them as ``image_ratings.tsv``, a table with one row per image. ``images`` also accepts volumes (``.nii.gz``, ``.nii``, ``.mgz`` or ``.mgh``): a PNG with their slices is created with ``generate_slices`` in ``slices_dir`` (by default the folder ``<name of the page>_images`` next to the page) and shown in the page, and the volume is the value of the selection and of the ratings. Files that are neither images nor volumes are reported and left out
* New ``is_fs_output`` function in ``freesurfertools``: tells if a folder is the output folder of a FreeSurfer subject (it has the ``mri``, ``surf``, ``label`` and ``scripts`` folders and ``mri/orig/001.mgz``), which the templates such as ``fsaverage`` are not. The quality control reports are only generated for these folders, and ``generate_cohort_qc_webpage`` selects the subjects with ``fs_ids`` (one identifier, a list or a text file); the folders that are not subjects get no report and are listed at the end of the index with the status ``not-freesurfer`` (with a warning when they were requested). The index has a box for each status and each rating to show any combination of them, a box in each row to leave it out, and a button to download the identifiers of the rows shown and ticked as a text file that ``fs_ids`` accepts
* New ``generate_cohort_qc_webpage`` function in ``freesurfertools``: creates ``<subjs_dir>/qcqa/index.html``, a table with one row per subject of the FreeSurfer subjects directory (processing status, holes and defects of the surfaces before the topology correction, eTIV, mean cortical thickness computed from the thickness maps, rating and a link to the individual report) that can be sorted and filtered, together with ``metadata/cohort_qc.tsv`` and ``metadata/cohort_qc.json``. With ``generate_reports=True`` it also generates the individual reports that are missing. When at least ``min_subjects`` (20) subjects have a morphometry table in their report, the index flags the regional measures (thickness and white surface area of the lobes and of the Desikan-Killiany regions, and volumes of the aseg) that are farther than ``outlier_threshold`` (4) robust standard deviations from the median of the cohort, and saves them in ``metadata/cohort_outliers.tsv``. ``max_workers`` generates several individual reports at the same time, each one in its own process. The ratings of all the subjects are exported to ``metadata/cohort_ratings.tsv`` (one row for the subject and one for each rated or commented figure), and ``subjects.js`` lists the reports so the individual reports can link to the previous and next subject
* New ``FreeSurferSubject.generate_qc_webpage`` method: creates the folder ``qcqa`` (``images``, ``metadata`` and ``index.html``) inside the FreeSurfer folder of the subject with a visual quality control report. The page starts with the metadata of the subject (processing status, FreeSurfer version, last line of ``recon-all.log``, mask volumes) and shows mosaics of the ``T1.mgz`` alone and overlaid with the binarized ``brainmask.mgz`` and ``wm.mgz`` and with the ``aparc+aseg``, ``aparc.a2009s+aseg`` and ``aparc.DKTatlas+aseg`` parcellations, colored with ``$FREESURFER_HOME/FreeSurferColorLUT.txt``, and with the lines where the white and pial surfaces intersect the slices. Four more figures, rendered with ``BrainPlotter.plot_hemispheres``, show the cortical thickness over the pial surfaces, the curvature over the white surfaces and the ``aparc`` and ``aparc.a2009s`` annotations over the inflated surfaces. The names and units of the maps are the ones of ``config/config.json``. With ``stats_table=True`` (the default) the table of ``create_subject_stats_table`` is saved as ``metadata/<subj_id>_stats_table.csv`` and shown in a Morphometry section: thickness and surface areas of the hemispheres and lobes, and a table with all the regional measures that can be filtered and sorted. Clicking a figure opens the full-size image in a new tab, a button prints the report or saves it as PDF with a layout for the page (also in the index of the cohort), and the keyboard can be used to review: ``j``/``k`` move between the figures, ``p``/``d``/``f`` rate the figure in view (the subject with Shift) and the arrow keys go to the previous and next subject. The page also has a table of global measures (volumes of ``aseg.stats``, surface area, mean cortical thickness computed from the thickness maps, and the holes and defects of the surfaces before the topology correction) and a rating widget (pass, doubtful or fail per figure and for the subject, with comments, downloaded as a JSON file). The helpers of the report are in the new ``freesurfertools_utils`` module. ``n_slices`` sets the number of slices along X, Y and Z and ``surf_views`` the views of the hemispheres
* ``config/config.json`` now has a ``metric`` field instead of ``metrics_units``: a dictionary with one entry per metric, such as ``"thickness": {"fullname": "Cortical thickness", "units": "mm"}``. ``get_units`` reads it (a plain ``{name: units}`` mapping or the old ``metrics_units`` key are still accepted in a custom configuration), and the new ``get_fullnames`` returns the full names
* Added the DOI of version 0.6.3 to ``CITATION.cff``
* The continuous integration now also tests Python 3.12 on Windows and macOS, so every combination of the three operating systems and Python 3.11 to 3.13 is tested
* Removed the unused ``.travis.yml`` (the CI runs on GitHub Actions) and the temporary ``environment_tmp.yaml``

0.6.3 (2026-11-04)
------------------

* Removed from ``examples-representative-workflows.ipynb`` a leftover call that saved the filtered tractogram to a fixed folder of the author's computer, which does not exist on other machines. The notebook already saves the TRK and TCK files to a temporary folder
* The header of the Talairach transform of the sample data no longer contains the name of the user who created it
* ``CITATION.cff`` lists the DOI of the concept as an identifier, and ``version`` and ``date-released`` identify the release. The DOI of each version is added to the file after its release, because Zenodo creates it when the release is published

0.6.2 (2026-11-04)
------------------

* A version tag is now published to PyPI only if the test suite passes: the publishing workflow has a ``tests`` job (``ruff`` and ``pytest``) that the PyPI job waits for
* ``pyvista`` is now installed with its ``jupyter`` extra (``pyvista[jupyter]``) in the dependencies, the requirement files and the environment files, so the notebook rendering works without a separate installation
* The sample data are now fetched with the DOI of the version of the Zenodo record (10.5281/zenodo.23702132) instead of the DOI of the concept (10.5281/zenodo.23702131), so the downloads keep matching their SHA-256 checksums if a new version of the record is published
* The unit of ``charm_dperp`` in ``config/config.json`` is now ``mm2/s``, as for the other diffusion metrics
* Removed ``config/viz_views_test.json``, which was not used
* Added the notebook ``examples-regression-checks.ipynb``, which reproduces the problems reported during the review and shows that they are fixed, and updated the introduction of ``clabtoolkit_examples.ipynb``

0.6.1 (2026-10-29)
------------------

* Added the ``save_path``, ``dpi`` and ``overwrite`` options to ``Connectome.plot_matrix``, to save the figure instead of showing it
* Added the ``groups`` option to ``Connectome.plot_matrix``, which orders the regions by group (given by region names or codes), separates the groups with lines and labels them
* Renamed the ``PointCloud`` class to ``PointsCloud``, ``merge_pointclouds`` to ``merge_pointsclouds`` and its ``pointclouds`` parameter to ``pclouds``. The old names are not kept as aliases
* Added ``PointsCloud.to_surface``, which converts the points to a surface with one triangular sphere per point and transfers the maps: maps with a colortable become a parcellation (optionally returned as ``AnnotParcellation`` objects) and the rest vertex-wise maps
* Added ``list_sample_data``, ``fetch_sample_data`` and ``get_sample_data_dir`` to ``misctools``. The sample data (the Colin27 average brain in the tallin space) is published in a Zenodo record (DOI 10.5281/zenodo.23702131): the surfaces, cortical maps and tractograms are downloaded the first time they are needed with ``pooch``, checked against their SHA-256 checksums and cached in the user cache folder (set ``CLABTOOLKIT_DATA_DIR`` to use another one), while the annotations, the parcellation and the transform are shipped with the package. ``pooch`` is now a dependency
* Reorganized the sample data of the package: ``data/parcellationtools`` is now ``data/parcellations``, the subject is ``sub-colin27``, the file names follow the BIDS entity order (``hemi`` before ``space``) and the annotations are ``.label.gii`` files. The surfaces, cortical maps and tractograms were removed from the package
* Added ``Surface.load_from_file`` support for GIFTI, VTK, PLY, OBJ and STL surfaces, ``Surface.save_surface`` GIFTI export and GIFTI shape maps in ``Surface.load_scalar_maps``
* ``compute_reg_val_fromannot`` now reads GIFTI maps
* Added ``Tractogram.remove_maps``, which removes one or several maps and their colortables
* ``AnnotParcellation.export_to_tsv`` gives the index 0 to the ``unknown`` region and numbers the other regions from 1
* The usage notebooks, the quickstart and the README now use the sample data retrieved from Zenodo instead of simulated data or FreeSurfer outputs, and the new notebook ``examples-representative-workflows.ipynb`` and the docs cards of the workflows and ``clabtoolkit_examples.ipynb`` were added
* The table of contents of the usage notebooks links to the headings, so it works in the VS Code outline, and typos were corrected

0.6.0 (2026-10-25)
------------------

* Added shape, indexing, iteration and the NumPy array protocol to ``RegionTimeSeries``
* Added the ``reload_config`` method to ``BrainPlotter``
* ``process_v_limits`` now accepts ``None`` and automatic limits
* ``compute_fc_matrix`` now accepts a selection of a single region
* ``BrainPlotter.plot`` keeps the maps in the order requested
* Colorbars take their font sizes from the figure configuration
* ``interpolate_on_tractogram`` keeps the points on the last voxel inside the interpolation grid
* ``load_scalar_maps`` only falls back to the morphometry reader for non-table files
* ``get_subjects`` validates the root directory and lists only directories
* Imported the colors in ``misctools_utils`` from ``colorstools``
* Documented every public function of ``misctools``, added module docstrings and an overview above the API listing in each module page
* Reorganized the documentation: task index, card grids with module icons in the API Reference and Examples pages, and a "What can you do with CLABTOOLKIT?" section in the README and the docs
* Usage examples no longer use fixed paths, and the examples of ``filter_by_mask`` and the simulated branches were added or fixed
* Extended the test suite (``BrainPlotter``, ``plot_hemispheres``, ``plot_scene``, ``create_carpet_plot``, ``RegionTimeSeries``, ``dicomtools`` and the ``misctools`` helpers), using fake plotters so the tests do not need a display
* Updated ``CONTRIBUTING.rst`` (coding standards, documentation build, maintainer-only releases) and included the css and svg files of the docs in ``MANIFEST.in``

0.5.3 (2026-10-22)
------------------

* Pointed the documentation badge to app.readthedocs.org, so it renders on PyPI instead of showing its alt text
* Included .zenodo.json in the source distribution (fixes the check-manifest step of the CI)

0.5.2 (2026-10-22)
------------------

* Updated the README (absolute image URLs so they render on PyPI, new badges and ecosystem figure)
* Added .zenodo.json so the Zenodo record has a description and complete metadata
* Added the Zenodo DOI of the toolkit to CITATION.cff and the README
* Replaced the LICENSE file by the unmodified Apache-2.0 text, so GitHub recognizes the license, and moved the copyright statement to a NOTICE file

0.5.1 (2026-10-21)
------------------

* Added CITATION.cff, with the citation of the toolkit paper (arXiv:2607.02638), so GitHub offers "Cite this repository"
* Included CITATION.cff in the source distribution
* Updated the release steps of CONTRIBUTING.rst: version and date of CITATION.cff, and the GitHub release that archives the version in Zenodo

0.5.0 (2026-10-21)
------------------

* Fixed the FA, VF, RA and GA maps of maps_from_tensor_eigenvalues in dwitools (FA used a factor of 0.5 instead of 3/2, VF and RA used the radial instead of the mean diffusivity, and GA was not the geodesic anisotropy). Maps computed with previous versions will change
* Fixed the gradient signs recovered by DiffusionScheme.from_bmatrix_array (they were always positive)
* Fixed delete_dwi_volumes and get_b0s reading only 5 b-values from bval files stored as a column, and added a check of the number of b-values against the number of volumes
* Fixed get_b0s crashing without an output name or a bval file and saving an empty image when no B0 was found; it now always returns (image, indices)
* Fixed delete_dwi_volumes returning a single path instead of a tuple when no volume was removed, and restored its docstring
* Added DiffusionScheme.simulate_dwi_acq_scheme to simulate shelled and cartesian (DSI) acquisition schemes
* Added save_path, non_blocking and window_size to DiffusionScheme.plot to save the scheme as an image, a vector graphic or an interactive HTML file
* DiffusionScheme.plot draws the directions as sphere meshes so they keep their 3D shading in notebooks and HTML files, uses the right range in the colorbar and places the DSI shells at their q-space radius
* Added window_size to BrainPlotter.plot, plot_hemispheres and plot_scene. Notebook figures now use PyVista's default window size (1024 x 768) instead of the monitor size, which overflowed the cell output
* Fixed the Gaussian smoothing of extract_centroid_from_volume and extract_mesh_from_volume in imagetools (the boolean dtype shrank the region and the mesh ignored the smoothing)
* extract_centroid_from_volume returns the voxel count of the input region, which fixes the region volumes reported by Parcellation.compute_centroids
* Fixed MorphologicalOperations.closing removing foreground voxels on the image border
* Fixed crop_image_from_mask excluding the last voxel of the mask on each axis
* Fixed create_spams with a dictionary lookup table and the name of the colored SPAM image
* spams2maxprob_from_volume and region_growing no longer modify their input arrays
* Fixed the session names of dicomtools losing the leading zero of the study time (a study at 09:15:30 gave 'ses-2024031291530' instead of 'ses-20240312091530'). Session folders of studies acquired before 10:00 will be named differently
* Fixed copy_dicom_file (and org_conv_dicoms) deleting the existing copy without copying the file again when overwrite=True
* The ses_id parameter of org_conv_dicoms and copy_dicom_file now sets the session label ('ses-<ses_id>'); it was ignored
* Fixed create_session_series_names failing without SeriesNumber, StudyDate or StudyTime, and copy_dicom_file failing on files that are not DICOMs
* org_conv_dicoms returns instead of exiting Python when no subjects are found, matches the subject IDs exactly (with or without 'sub-'), accepts acq_date as MM/DD/YYYY or YYYY-MM-DD, and matches the demographics rows by exact participant ID
* Added the example notebooks for the imagetools, dwitools and dicomtools modules
* Renamed get_ids2process to get_fullids2process in pipelinetools, with a source parameter ('folders' or 'files') to build the Full IDs from the sub-* folders or from the image files
* The suffix column of get_bids_database_table is now named Type, and the tables of pipelinetools use the original names of the BIDS entities (Participant, Session, Run, ...) followed by Type, Extension, Full_path and Count. Code reading these columns by their old names must be updated
* entities_to_table and process_file accept pathlib.Path objects. entities_to_table raises ValueError instead of TypeError when filepath is None
* Added the param entity (Parameter) and the dwimap suffix to the BIDS configuration, for the maps derived from DWI
* update_figure_config validates all its parameters before applying any, so a call with an invalid value no longer leaves the figure configuration partially updated
* Corrected the docstrings of the BrainPlotter themes and figure configuration: default auto_save values, default figure settings and the list of themes
* Added the example notebook for the pipelinetools module
* Added test suites for the pipelinetools, dicomtools, imagetools, segmentationtools and visualizationtools modules
* Updated CONTRIBUTING.rst (development setup, CI checks, tests, release steps and issue links), tox.ini (Python 3.11-3.13 and the lint checks) and the version and Python requirements of DOCUMENTATION.md
* Fixed the formatting of the pipelinetools docstrings that produced warnings in the documentation build

0.4.5 (2026-08-28)
------------------

* Added create_5tt to parcellationtools to generate MRtrix3 5TT images
* Added a method to merge the cortical gray matter with the white matter adjacent to the cortex, and used the merged image to build the 5TT image
* Added the apply_affine method to the Surface, PointCloud and Tractogram classes, with an inplace option
* Added connected components detection for binary images
* Added the option to interpolate on Parcellation objects
* Added a method to compare dictionaries
* Added the process_subject function to bidstools
* Added the brain_pos_col and cb_pos functions to build_visualization_layout
* Added the ventral DC to the list of subcortical regions
* Added examples for create_5tt, merge_ctx_wm, apply_cras and apply_affine
* Refactored the visualizationtools module and fixed several plotting errors
* Renamed the force parameter to overwrite in all the functions and methods writing files
* Renamed the transform method of the PointCloud class to apply_affine
* Fixed the apply_cras method of the Surface class
* Fixed a bug in the subject selection of bidstools
* Fixed the line spacing, the append handling and the header lines of export_to_lutctab in colorstools
* Fixed the anchors, the links and the FreeSurfer paths of the notebooks
* Silenced the tight_layout warning of create_carpet_plot
* Raised the minimum Python version to 3.11 and adopted the built-in generics and the union operator in the type hints

0.4.4 (2026-07-17)
------------------

* Added get/set accessor methods for Parcellation attributes (data, affine, index, names and colors) with validation
* Added support for organizing DICOM folders without requiring individual per-series folders
* Improved the method to compress DICOM sessions
* Fixed save_tractogram writing the wrong format when overwriting an existing file
* Fixed colortable loading in tracttools for point-only maps and for maps absent from both data_per_point and data_per_streamline
* Fixed tractogram merging in tracttools
* Fixed out_image=None crash and added pathlib.Path support in delete_dwi_volumes
* Fixed docstrings and type hints in tracttools
* Renamed the streamline point count variable to nb_points for consistency
* Removed surf as a variable name for tractograms
* Removed the old connectome and old_dwitool modules (use connectivitytools and dwitools instead)
* Reorganized the package imports
* Documented the tracttools, pointstools and colorstools modules for the first time
* Corrected the module documentation to match the actual API

0.4.3 (2026-06-10)
------------------

* Added compute_fc_matrix method to Parcellation class
* Added get_info method to Connectome and Parcellation classes
* Added create_carpet_plot function in visualizationtools
* Added compute_scalar_maps_from_tensor in diffusiontools
* Added RegionTimeSeries object and integration across the package
* Added method to generate connectomes
* Added connected components computation from edge arrays
* Added region lookup methods in AnnotParcellation
* Added comprehensive get_info() for AnnotParcellation
* Added method to binarize and dilate 3D arrays by millimeter distance
* Added support for pathlib.Path objects as inputs
* Added option to make TSV file compatible with templateflow
* Added new colors to the bcolors class
* Added bundle id map and updated names
* Added notebook with examples for OHBM 2026
* Added new ecosystem figure and logo
* Refactored stats_from_vector for edge cases with nonzeros_only=True
* Refactored AnnotParcellation gii2annot/annot2gii to use nibabel instead of FreeSurfer mris_convert
* Extended merge_to_4d method to deal with DWI data
* Fixed strict entity and suffix validation in is_bids_filename
* Fixed pyvista notebook crash from threaded display
* Fixed color table names bug
* Fixed dimensions field bugs ("dims" vs "dim")
* Multiple bug fixes, dependency updates, and documentation improvements

0.4.1 (2026-02-19)
------------------

* Major refactoring of Parcellation class with improved attribute handling
* Enhanced color table loading and export with multiple format support
* Added region adjacency computation to Parcellation
* Improved BIDS file entity extraction with parallel processing
* Added DiffusionScheme class for gradient visualization
* Enhanced Connectome class initialization and metrics computation
* Added derivatives inventory functionality
* Improved surface tools with PyVista fallback support
* Added usage examples notebooks
* Multiple bug fixes in mask handling, color processing, and data type conversion
* Improved documentation and code organization

0.3.4 (2025-01-09)
------------------

* Enhanced documentation and ReadTheDocs configuration
* Moved region growing method to imagetools module  
* Improved Sphinx autodoc configuration for better API documentation
* Multiple improvements to surface visualization and plotting functionality
* Added new morphometry and connectivity analysis tools
* Enhanced BIDS dataset handling and entity management
* Improved surface mesh operations and color mapping
* Added network analysis tools and visualization capabilities

0.3.1 (2025-05-22)
------------------

* Fourth release on PyPI. 
