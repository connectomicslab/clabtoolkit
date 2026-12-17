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
- ``copy()``: Copy with its own outlines and mask

ImageSlice
~~~~~~~~~~
A plane of a volume, sampled in world coordinates, with the intersection of each outline. Made by
``Volume.get_slice``.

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
