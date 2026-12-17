volumetools module
==================

The volumetools module represents a 3D image with its affine (``Volume``) and the slices extracted from it
(``ImageSlice``). A volume carries **outlines**, surfaces whose intersection with each slice is drawn as a
line, and a **mask**, a closed surface or a binary image limiting the slices to its inside. Both are kept
as surfaces and evaluated on each slice, never rasterized into voxels, so the outlines stay as precise as
the surfaces.

Key Features
------------
- Volumes from image files, nibabel images or arrays with their affine
- Sampling of the image at world positions (mm), exact for oblique images
- Outlines of surfaces (``Surface`` objects, surface files, PyVista meshes or vertex/face arrays), with a
  name, a color and a line width
- Surfaces in FreeSurfer tkRAS space shifted to the scanner space of the image, with the c_ras taken
  from a ``talairach.lta`` file or its values, from the header of FreeSurfer images (.mgz), or from the
  header of FreeSurfer surface files
- Warnings for surfaces probably in the wrong space: a FreeSurfer surface file (whose header records a
  c_ras) given in scanner space, or a surface lying mostly outside the image
- Masks from closed surfaces (open surfaces are refused, inward faces are flipped) or binary images
- Axial, coronal and sagittal slices, optionally limited to a box, with the intersection of each outline
- Outlines drawn by the orthogonal viewer of ``visualizationtools`` (``OrthoViewer``, ``plot_volume``)
- Cutaway figures: the faces of a cut (half, quarter or octant of the volume) as slices, and the
  outlines as surfaces to cut the same way with ``Surface.clip``, drawn together by
  ``BrainPlotter.plot_scene``

API reference
-------------

.. automodule:: clabtoolkit.volumetools
   :members:
   :undoc-members:
   :show-inheritance:

Main Classes
------------

Volume
~~~~~~
A 3D image with its affine, its outlines and its mask.

Key Methods:
- ``sample()``: Values of the image at world positions
- ``add_outline()``: Add a surface drawn as an outline on the slices
- ``list_outlines()``, ``get_outline()``, ``remove_outline()``: Manage the outlines
- ``set_mask()``, ``clear_mask()``: Limit the slices to the inside of a closed surface or a binary image
- ``get_slice()``: Extract an axial, coronal or sagittal slice
- ``cutaway()``: The slices on the faces of a cut, for cutaway figures
- ``get_outline_surface()``: An outline as a ``Surface``, in the space of the image
- ``copy()``: Copy with its own outlines and mask

ImageSlice
~~~~~~~~~~
A plane of a volume, sampled in world coordinates, with the intersection of each outline. Made by
``Volume.get_slice`` and ``Volume.cutaway``, and drawn by ``BrainPlotter.plot_scene`` in gray levels,
with its outlines as tubes.

Common Usage Examples
---------------------

Outlines of FreeSurfer surfaces on the T1 image of the subject::

    from clabtoolkit.volumetools import Volume
    from clabtoolkit.visualizationtools import OrthoViewer

    vol = Volume("subjects/bert/mri/T1.mgz")

    # FreeSurfer surfaces are in tkRAS space; a .mgz image knows the shift to the scanner space
    vol.add_outline("subjects/bert/surf/lh.pial", color="red", space="tkras")
    vol.add_outline("subjects/bert/surf/lh.white", color="yellow", width=1.5, space="tkras")

    # Scroll through the slices: the outlines follow the cursor (key ``o`` hides them)
    OrthoViewer(vol).show()

BEM surfaces on a NIfTI image. Surface files written by FreeSurfer record the c_ras in their header;
for those that do not, give the c_ras of the subject::

    vol = Volume("flash5.nii.gz")
    for name in ("inner_skull", "outer_skull", "outer_skin"):
        vol.add_outline(f"bem/{name}.surf", name=name, space="tkras",
                        cras="mri/transforms/talairach.lta")

A slice limited to the head, with the intersection of each outline::

    vol.set_mask("bem/outer_skin.surf", space="tkras", cras="mri/transforms/talairach.lta")
    axial = vol.get_slice("axial", at=20.0)
    axial.mesh                                # plane with the "intensity" point data
    axial.outlines["inner_skull"]["mesh"]     # lines of the inner skull on the slice

Cutaway figures
---------------

A cutaway figure shows the surfaces cut open, with the image in the cut. There is no dedicated function:
the volume gives the faces of the cut (``Volume.cutaway``), each surface is cut the same way
(``Surface.clip``), and ``BrainPlotter.plot_scene`` draws them together. The removed part is given by
letters relative to a point ``at`` (mm, scanner space): R/L along x, A/P along y and S/I along z, at
most one letter per axis.

- ``"S"`` removes everything above ``at``: one face, a whole axial slice.
- ``"AS"`` removes the anterior-superior quarter: two faces, half slices.
- ``"LAS"`` removes the left-anterior-superior octant: three faces, quarter slices.

The outlines of the volume are already in the space of the image (FreeSurfer surfaces were shifted
from tkRAS when they were added), so ``get_outline_surface`` gives surfaces that line up with the slices.

The top of the head removed, with the BEM surfaces::

    import numpy as np
    from clabtoolkit.volumetools import Volume
    from clabtoolkit.visualizationtools import BrainPlotter

    vol = Volume("mri/T1.mgz")
    colors = {"inner_skull": "gold", "outer_skull": "dodgerblue", "outer_skin": "salmon"}
    for name, color in colors.items():
        vol.add_outline(f"bem/{name}.surf", name=name, color=color, space="tkras")
    vol.set_mask("bem/outer_skin.surf", space="tkras")   # no image outside the head

    center = np.array(vol.get_outline("outer_skin")["mesh"].center)
    at, remove = center + (0, 0, 20), "S"
    scene = vol.cutaway(at, remove) + [
        vol.get_outline_surface(name).clip(at, remove) for name in vol.list_outlines()
    ]
    BrainPlotter().plot_scene(scene, views=(0.3, -1, 1.2), colorbar=False)

An octant, seen from the left-anterior-superior side, into the notch. ``views`` also accepts a
direction: from the objects toward the viewer, in world axes (x right, y anterior, z superior)::

    at, remove = center + (0, 0, 10), "LAS"
    scene = vol.cutaway(at, remove) + [
        vol.get_outline_surface(name).clip(at, remove) for name in vol.list_outlines()
    ]
    BrainPlotter().plot_scene(scene, views=(-1, 1, 0.8), colorbar=False)

A stepped cut: each surface cut a little higher than the one inside it, so every layer shows. The
image is at the lowest cut, with the rim of the inner surface only: the outer surfaces are cut higher,
so their rims on this slice would not mark their cut edges::

    heights = {"inner_skull": 0, "outer_skull": 15, "outer_skin": 30}
    scene = vol.cutaway(center, "S", outlines=["inner_skull"]) + [
        vol.get_outline_surface(name).clip(center + (0, 0, h), "S")
        for name, h in heights.items()
    ]
    BrainPlotter().plot_scene(scene, views=(0.2, -0.8, 1.5), colorbar=False)

For print, save any of these scenes as a PNG with a transparent background, rendered at twice the
window size (here 2400 x 2400 pixels, 20 cm wide at 300 dpi)::

    BrainPlotter().plot_scene(
        scene, views=(-1, 1, 0.8), colorbar=False, save_path="cutaway.png",
        window_size=(1200, 1200), scale=2, transparent_background=True,
    )

The image is drawn in gray levels between the display limits of the volume (``clim``); a
``scene_config`` changes them, for example ``{"intensity": {"colormap": "bone", "v_limits": (0, 120)}}``.
