"""The freesurfertools module provides comprehensive integration with the FreeSurfer
neuroimaging suite, enabling processing of cortical surfaces, annotation files, and
morphometric data.
"""

import copy
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime
from glob import glob
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

from . import bidstools as cltbids
from . import colorstools as cltcol
from . import freesurfertools_utils as fsutils

# Importing local modules
from . import misctools as cltmisc
from . import misctools_utils as cltmisc_utils


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############              Section 1: Class to work with Annotation Files                ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class AnnotParcellation:
    """
    This class contains methods to work with FreeSurfer annot files
    # Implemented methods:
    # - Correct the parcellation by refilling the vertices from the cortex label file that do not have a label in the annotation file
    # - Convert FreeSurfer annot files to gcs files
    # - Group regions to create a coarser parcellation (group_into_lobes, group_by_names)
    # Methods to be implemented:
    # Removing regions from the parcellation
    # Correct parcellations by removing small clusters of vertices labeled inside another region
    """

    ####################################################################################################
    def __init__(
        self,
        parc_file: str | Path = None,
        annot_id: str = None,
        ref_surf: str | Path = None,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        codes: np.ndarray = None,
        regtable: np.ndarray = None,
        regnames: list[str] = None,
        hemi: str = None,
    ):
        """
        Initialize the AnnotParcellation object

        The parcellation is loaded from a file (``parc_file``), built from vertex-wise
        values and their colortable (``codes`` and ``regtable``), or left empty when
        neither is given.

        Parameters
        ----------
        parc_file : str or Path, optional
            Path to the parcellation file (annot, gii, or gcs format). If None, the object is initialized without loading any file.

        annot_id : str, optional
            Annotation ID to use for the parcellation. If None, uses the file name without extension.

        ref_surf : str or Path, optional
            Reference surface for conversion. If None, uses the default FreeSurfer white surface.

        cont_tech : str, optional
            Container technology to use (e.g., 'local', 'docker'). Default is 'local'.

        cont_image : str or Path, optional
            Container image to use. If None, uses the default for the specified container technology.

        codes : np.ndarray, optional
            Vertex-wise region codes, one integer value per vertex. Requires ``regtable``
            and cannot be combined with ``parc_file``.

        regtable : np.ndarray, optional
            Colortable of the regions, an (n_regions, 5) array whose columns are R, G, B,
            alpha and the region code found in ``codes``. Colors may be given between 0
            and 255 or between 0 and 1 (as stored in ``Surface.colortables``); the latter
            are rescaled to 0-255.

        regnames : list of str, optional
            Region names, one per row of ``regtable``. If None, the names are generated
            as 'auto-roi-001', 'auto-roi-002', ...

        hemi : str, optional
            Hemisphere ('lh' or 'rh') of a parcellation built from ``codes``. Ignored when
            loading a file, whose hemisphere is detected from its name.

        Raises
        ------
        ValueError
            If ``parc_file`` and ``codes`` are both given, or if ``codes``,
            ``regtable`` and ``regnames`` are not consistent.

        Examples
        --------
        >>> annot = AnnotParcellation('lh.aparc.annot')
        >>>
        >>> # From vertex-wise values and a colortable
        >>> regtable = np.array([[255, 0, 0, 0, 255], [0, 0, 255, 0, 16711680]])
        >>> annot = AnnotParcellation(
        ...     codes=np.array([255, 255, 16711680]),
        ...     regtable=regtable,
        ...     regnames=['red', 'blue'],
        ...     annot_id='two_regions',
        ...     hemi='lh',
        ... )
        """

        if parc_file is not None and codes is not None:
            raise ValueError(
                "parc_file and codes cannot be given together: the parcellation is "
                "either loaded from a file or built from vertex-wise values"
            )

        if codes is None and (regtable is not None or regnames is not None):
            raise ValueError("regtable and regnames require the vertex-wise codes")

        # If parc_file is provided, load it
        if parc_file is not None:
            if isinstance(parc_file, Path):
                parc_file = str(parc_file)

            if annot_id is None:
                annot_id = os.path.splitext(os.path.basename(parc_file))[0]

            self.filename = parc_file
            self.load_from_file(parc_file, annot_id, ref_surf, cont_tech, cont_image)

        else:
            self.id = annot_id
            self.filename = None
            self.path = None
            self.name = None
            self.hemi = None
            self.codes = None
            self.regtable = None
            self.regnames = None

            if codes is not None:
                self._load_from_vertexwise(codes, regtable, regnames, annot_id, hemi)

    ####################################################################################################
    def _load_from_vertexwise(
        self,
        codes: np.ndarray,
        regtable: np.ndarray,
        regnames: list[str] = None,
        annot_id: str = None,
        hemi: str = None,
    ):
        """
        Validate vertex-wise codes and their colortable, and store them in the object.

        Works on copies, so the arrays and the list given are never modified. The
        colors are stored between 0 and 255 and the colortable as integers, as for an
        annotation loaded from a file. Regions of the colortable that do not appear in
        ``codes`` are removed.

        Parameters
        ----------
        codes : np.ndarray
            Vertex-wise region codes.

        regtable : np.ndarray
            (n_regions, 5) colortable: R, G, B, alpha and region code.

        regnames : list of str, optional
            Region names. If None, they are generated.

        annot_id : str, optional
            Annotation ID.

        hemi : str, optional
            Hemisphere.

        Raises
        ------
        ValueError
            If the inputs are not consistent, or if no value of ``codes`` belongs to
            the colortable.
        """

        if regtable is None:
            raise ValueError(
                "A colortable (regtable) is required to build the parcellation"
            )

        codes = np.asarray(codes)
        if codes.ndim != 1 or codes.size == 0:
            raise ValueError(
                f"codes must be a non-empty 1D array of vertex-wise values, got shape {codes.shape}"
            )
        if not np.issubdtype(codes.dtype, np.number) or not np.all(
            codes == np.round(codes)
        ):
            raise ValueError("codes must contain integer values")
        codes = codes.astype(np.int32)

        regtable = np.array(regtable, dtype=np.float64)  # copy
        if regtable.ndim != 2 or regtable.shape[1] != 5:
            raise ValueError(
                "regtable must be an (n_regions, 5) array with the columns "
                f"R, G, B, alpha and region code, got shape {regtable.shape}"
            )

        if regnames is None:
            regnames = cltmisc.create_names_from_indices(
                np.arange(1, regtable.shape[0] + 1),
                padding=max(len(str(regtable.shape[0])), 3),
            )
        else:
            if isinstance(regnames, str):
                regnames = [regnames]
            regnames = [str(name) for name in regnames]
            if len(regnames) != regtable.shape[0]:
                raise ValueError(
                    f"{len(regnames)} region names were given for a colortable "
                    f"with {regtable.shape[0]} regions"
                )

        if not np.any(np.isin(codes, regtable[:, 4])):
            raise ValueError("None of the vertex-wise values belongs to the colortable")

        # Colors between 0 and 1 (Surface colortables) are rescaled here, rounding
        # instead of truncating
        if np.max(regtable[:, 0:3]) <= 1.0:
            regtable[:, 0:3] = np.rint(regtable[:, 0:3] * 255)

        self.create_from_data(codes, regtable, regnames, annot_id=annot_id, hemi=hemi)

        # Integer colortable, as for an annotation read from a file
        self.regtable = np.rint(self.regtable).astype(np.int32)

    ####################################################################################################
    def load_from_file(
        self,
        parc_file: str | Path,
        annot_id: str = None,
        ref_surf: str | Path = None,
        cont_tech: str = "local",
        cont_image: str | Path = None,
    ):
        """
        Load parcellation data from file

        Parameters
        ----------
        parc_file : str or Path
            Path to the parcellation file (annot, gii, or gcs format)

        annot_id : str, optional
            Annotation ID to use for the parcellation. If None, uses the file name.

        ref_surf : str or Path, optional
            Reference surface for conversion. If None, uses the default FreeSurfer white surface.

        cont_tech : str, optional
            Container technology to use (e.g., 'local', 'docker'). Default is 'local'.

        cont_image : str or Path, optional
            Container image to use. If None, uses the default for the specified container technology.

        Notes
        -----
        This method checks for consistency between the region codes, color table
        and region names.
        If there are codes in the table that are not in the vertex-wise data,
        those entries will be removed from the table and the region names list.

        Raises
        ------
        ValueError
            If the parcellation file does not exist.

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/bert/label/lh.aparc.annot')
        >>> annot.get_info()

        """

        if isinstance(parc_file, Path):
            parc_file = str(parc_file)

        if ref_surf is not None:
            if isinstance(ref_surf, Path):
                ref_surf = str(ref_surf)

        self.filename = parc_file

        # Verify if the file exists
        if not os.path.exists(self.filename):
            raise ValueError("The parcellation file does not exist")

        # Extracting the filename, folder and name
        self.path = os.path.dirname(self.filename)
        self.name = os.path.basename(self.filename)

        # If annot_id is provided, use it as the name
        if annot_id is not None:
            self.id = annot_id
        else:
            # If annot_id is not provided, use the file name without extension
            self.id = os.path.splitext(self.name)[0]

        # Detecting the hemisphere
        temp_name = self.name.lower()
        # Find in the string annot_name if it is lh. or rh.
        hemi = detect_hemi(temp_name)
        self.hemi = hemi

        # GIFTI and GCS files are converted to a temporary .annot file, so that no
        # existing annotation next to them is overwritten
        tmp_dir = None
        if self.name.endswith(".annot"):
            annot_file = self.filename
        elif self.name.endswith((".gii", ".gcs")):
            tmp_dir = tempfile.mkdtemp(prefix="annot_")
            annot_file = os.path.join(tmp_dir, "converted.annot")
            if self.name.endswith(".gii"):
                AnnotParcellation.gii2annot(self.filename, annot_file=annot_file)
            else:
                AnnotParcellation.gcs2annot(self.filename, annot_file=annot_file)
        else:
            raise ValueError(
                f"Unsupported parcellation file: {self.name}. "
                "Expected a .annot, .gii or .gcs file."
            )

        # Read the annot file using nibabel
        try:
            codes, reg_table, reg_names = nib.freesurfer.read_annot(
                annot_file, orig_ids=True
            )
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        # Correcting region names
        reg_names = [name.decode("utf-8") for name in reg_names]
        reg_names = cltmisc.correct_names(reg_names)

        # Detect the codes in the table that are not in the vertex wise data
        # Find the indexes where the codes are not in the vertex wise data
        tmp_ind = np.where(~np.isin(reg_table[:, 4], np.unique(codes)))[0]

        # If there are codes that are not in the vertex wise data, then remove them from the table
        if tmp_ind.size > 0:
            reg_table = np.delete(reg_table, tmp_ind, axis=0)
            reg_names = np.delete(reg_names, tmp_ind).tolist()

        # Storing the codes, colors and names in the object
        self.codes = codes
        self.regtable = reg_table
        self.regnames = reg_names

    ####################################################################################################
    def get_info(self, verbose: bool = True):
        """
        Display and return comprehensive information about the AnnotParcellation object.

        Provides a formatted overview of the parcellation including identification,
        vertex statistics, region table properties, and label consistency checks.
        Useful for quick inspection and validation of annotation data.

        The method displays:

            - Basic annotation identification (name, ID, hemisphere, file path)
            - Vertex statistics (total vertices, unique labels found)
            - Region table properties (number of defined regions)
            - Label consistency (labels present in vertices but absent from table,
              and regions defined in table but absent from vertices)

        Parameters
        ----------
        verbose : bool, optional
            If True, prints the information in a formatted table. If False, only returns the info dictionary without printing. Default is True.

        Returns
        -------
        info : dict
            Dictionary containing the following keys:

            - 'name' : str
              Annotation filename or None if not loaded from file.

            - 'id' : str
              Annotation identifier string.

            - 'hemi' : str or None
              Hemisphere ('lh', 'rh', or None if not detected).

            - 'filename' : str or None
              Full path to the annotation file, or None.

            - 'n_vertices' : int
              Total number of vertices in the vertex-wise label array.

            - 'n_regions_table' : int
              Number of regions defined in the color/region table (regtable).

            - 'n_unique_labels' : int
              Number of distinct label values found across all vertices.

            - 'labels_not_in_table' : list
              List of label values present in the vertex array (codes) that
              have no corresponding entry in the region table. Ideally empty.

            - 'regions_not_in_vertices' : list
              List of region names whose table codes do not appear in any
              vertex. These are defined but unused regions.

        Notes
        -----
        Label consistency checks are only performed when parcellation data has
        been loaded (i.e., self.codes and self.regtable are not None).

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/bert/label/lh.aparc.annot')
        >>> info = annot.get_info()
        ╔════════════════════════════════════════════════════════════════╗
        ║               ANNOTATION PARCELLATION INFO                     ║
        ╠════════════════════════════════════════════════════════════════╣
        ║ Name   : lh.aparc.annot                                        ║
        ║ ID     : lh.aparc                                              ║
        ║ Hemi   : lh                                                    ║
        ║ File   : /opt/freesurfer/subjects/bert/label/lh.aparc.annot    ║
        ╠════════════════════════════════════════════════════════════════╣
        ║ VERTEX STATISTICS                                              ║
        ║   Total vertices   :    163,842                                ║
        ║   Unique labels    :         36                                ║
        ╠════════════════════════════════════════════════════════════════╣
        ║ REGION TABLE                                                   ║
        ║   Regions defined  :         36                                ║
        ╠════════════════════════════════════════════════════════════════╣
        ║ LABEL CONSISTENCY                                              ║
        ║   Labels not in table     :  0                                 ║
        ║   Regions not in vertices :  0                                 ║
        ╚════════════════════════════════════════════════════════════════╝
        """
        width = 64  # content width (excluding border characters)

        def print_line(content, w=width):
            print(f"║{content.ljust(w)}║")

        # ── gather info ──────────────────────────────────────────────────────────
        info = {
            "name": self.name,
            "id": self.id,
            "hemi": self.hemi,
            "filename": self.filename,
            "n_vertices": None,
            "n_regions_table": None,
            "n_unique_labels": None,
            "labels_not_in_table": [],
            "regions_not_in_vertices": [],
        }

        if self.codes is not None:
            unique_labels = np.unique(self.codes)
            info["n_vertices"] = len(self.codes)
            info["n_unique_labels"] = len(unique_labels)

        if self.regtable is not None:
            info["n_regions_table"] = np.shape(self.regtable)[0]

        if self.codes is not None and self.regtable is not None:
            table_codes = set(self.regtable[:, 4].astype(int))
            vertex_codes = {int(c) for c in np.unique(self.codes)}

            # Labels found on vertices but missing from the table
            info["labels_not_in_table"] = sorted(vertex_codes - table_codes)

            # Regions defined in the table but absent from all vertices
            missing_idx = [
                i
                for i, code in enumerate(self.regtable[:, 4].astype(int))
                if code not in vertex_codes
            ]
            info["regions_not_in_vertices"] = (
                [self.regnames[i] for i in missing_idx]
                if self.regnames is not None
                else missing_idx
            )

        # ── print ─────────────────────────────────────────────────────────────────
        if verbose:
            print("╔" + "═" * width + "╗")
            print_line("  ANNOTATION PARCELLATION INFO".center(width))
            print("╠" + "═" * width + "╣")

            # Identification block
            name_val = self.name if self.name else "N/A"
            id_val = self.id if self.id else "N/A"
            hemi_val = self.hemi if self.hemi else "N/A"
            file_val = self.filename if self.filename else "N/A"

            # Truncate long paths to fit the box
            max_val_width = width - 12
            if len(file_val) > max_val_width:
                file_val = "..." + file_val[-(max_val_width - 3) :]

            print_line(f"  Name   : {name_val}")
            print_line(f"  ID     : {id_val}")
            print_line(f"  Hemi   : {hemi_val}")
            print_line(f"  File   : {file_val}")

            # Vertex statistics block
            print("╠" + "═" * width + "╣")
            print_line("  VERTEX STATISTICS")
            if info["n_vertices"] is not None:
                print_line(f"    Total vertices   : {info['n_vertices']:>10,}")
                print_line(f"    Unique labels    : {info['n_unique_labels']:>10,}")
            else:
                print_line("    No vertex data loaded")

            # Region table block
            print("╠" + "═" * width + "╣")
            print_line("  REGION TABLE")
            if info["n_regions_table"] is not None:
                print_line(f"    Regions defined  : {info['n_regions_table']:>10,}")
            else:
                print_line("    No region table loaded")

            # Label consistency block
            print("╠" + "═" * width + "╣")
            print_line("  LABEL CONSISTENCY")
            n_missing_table = len(info["labels_not_in_table"])
            n_missing_verts = len(info["regions_not_in_vertices"])
            print_line(f"    Labels not in table     : {n_missing_table:>4}")

            if n_missing_table > 0:
                labels_str = ", ".join(str(v) for v in info["labels_not_in_table"])
                # Wrap if too long
                max_w = width - 6
                if len(labels_str) > max_w:
                    labels_str = labels_str[: max_w - 3] + "..."
                print_line(f"      ↳ codes : {labels_str}")

            print_line(f"    Regions not in vertices : {n_missing_verts:>4}")
            if n_missing_verts > 0:
                names_str = ", ".join(str(v) for v in info["regions_not_in_vertices"])
                max_w = width - 6
                if len(names_str) > max_w:
                    names_str = names_str[: max_w - 3] + "..."
                print_line(f"      ↳ names : {names_str}")

            print("╚" + "═" * width + "╝")

        return info

    ####################################################################################################
    def is_loaded(self):
        """Check if parcellation data has been loaded"""
        return self.codes is not None

    ####################################################################################################
    def create_from_data(
        self, codes, regtable, regnames, annot_id, hemi="lh", filename=None
    ):
        """
        Create parcellation from existing data arrays.
        This method is useful for creating an AnnotParcellation object from data that may have been
        generated or modified in memory, rather than loaded from a file. It ensures that the internal
        state of the object is consistent and that the region codes, colors, and names are aligned with
        the vertex-wise data.

        Parameters
        ----------
        codes : array-like
            Vertex-wise region codes

        regtable : array-like
            Region table with colors and codes

        regnames : list
            List of region names

        annot_id : str
            Annotation ID for the parcellation

        hemi : str, optional
            Hemisphere ('lh' or 'rh')

        filename : str, optional
            Associated filename

        Notes
        -----
        This method checks for consistency between the region codes, color table
        and region names.
        If there are codes in the table that are not in the vertex-wise data,
        those entries will be removed from the table and the region names list.

        """
        self.id = annot_id
        self.codes = codes

        # Check if the range of colors is between 0 and 255 in the regtable. If it is not. Convert it
        if np.max(regtable[:, 0:3]) <= 1.0:
            regtable[:, 0:3] = (regtable[:, 0:3] * 255).astype(int)

        # Detect the codes in the table that are not in the vertex wise data
        # Find the indexes where the codes are not in the vertex wise data
        tmp_ind = np.where(~np.isin(regtable[:, 4], np.unique(codes)))[0]

        # If there are codes that are not in the vertex wise data, then remove them from the table
        if tmp_ind.size > 0:
            regtable = np.delete(regtable, tmp_ind, axis=0)
            regnames = np.delete(regnames, tmp_ind).tolist()

        # Storing the codes, colors and names in the object

        self.regtable = regtable
        self.regnames = regnames
        self.hemi = hemi
        self.filename = filename
        if filename:
            self.path = os.path.dirname(filename)
            self.name = os.path.basename(filename)

    ####################################################################################################
    @classmethod
    def simulate_annotation(
        cls,
        surface=None,
        n_regions: int = 10,
        region_names: list[str] = None,
        colors: list | np.ndarray = None,
        annot_id: str = "simulated",
        hemi: str = None,
        seed: int = None,
    ) -> "AnnotParcellation":
        """
        Create a simulated surface parcellation by splitting a surface into regions.

        Builds an AnnotParcellation whose regions are spatially contiguous patches
        of the supplied surface, which is useful to test, benchmark or demonstrate
        any code that consumes annotations without depending on a real FreeSurfer
        parcellation being available.

        The regions are grown from evenly spread seed vertices along the edges of
        the mesh, so every region is a connected patch of the surface, as in a real
        parcellation, and every vertex receives a label.

        Parameters
        ----------
        surface : str, Path or Surface
            Surface the parcellation is built on. File paths are loaded with
            :class:`clabtoolkit.surfacetools.Surface`, and Surface objects are used
            directly without being modified.

        n_regions : int, default 10
            Number of regions to simulate. Must be between 1 and the number of
            vertices of the surface.

        region_names : list of str, optional
            Names of the regions, one per region. If None, or if the number of
            names does not match ``n_regions``, names are generated automatically
            as 'region-001', 'region-002', ... and a warning is issued when a
            mismatching list was supplied.

        colors : list or np.ndarray, optional
            Colors of the regions, one per region, as hexadecimal strings or as an
            (n_regions, 3) array of RGB values. If None, or if the number of colors
            does not match ``n_regions``, distinguishable colors are generated
            automatically and a warning is issued when a mismatching list was
            supplied.

        annot_id : str, default 'simulated'
            Annotation ID stored in the resulting object.

        hemi : {'lh', 'rh'}, optional
            Hemisphere designation. If None, it is taken from the surface, falling
            back to 'lh'.

        seed : int, optional
            Seed for the random number generator. Passing a seed makes both the
            region layout and the generated colors reproducible.

        Returns
        -------
        AnnotParcellation
            Simulated parcellation, ready to be saved with
            :meth:`save_annotation` or attached to a surface with
            ``Surface.load_annotation``.

        Raises
        ------
        ValueError
            If ``surface`` is not a path or a Surface, if the surface holds no
            geometry, if ``n_regions`` is outside [1, n_vertices], or if the
            supplied colors are not all different, since FreeSurfer identifies a
            region by the packed RGB value of its color.

        See Also
        --------
        create_from_data : Build a parcellation from existing arrays.
        save_annotation : Write the parcellation to a FreeSurfer .annot file.

        Notes
        -----
        The seed vertices are chosen by farthest point sampling, which spreads them
        over the surface and yields regions of comparable size, and the labels are
        then grown simultaneously from every seed over the mesh graph returned by
        ``Surface.get_edges``. Vertices belonging to a connected component without
        any seed are assigned to the closest seed in Euclidean distance.

        The result is a plausible-looking parcellation for testing purposes only.
        It carries no anatomical meaning and must never be used as a real atlas.

        Examples
        --------
        >>> # From a surface file, with generated names and colors
        >>> parc = AnnotParcellation.simulate_annotation(
        ...     '/opt/freesurfer/subjects/fsaverage/surf/lh.pial', n_regions=12, seed=0
        ... )
        >>> parc.get_info(verbose=False)                        # doctest: +SKIP
        >>>
        >>> # From a Surface object, with explicit names and colors
        >>> from clabtoolkit.surfacetools import Surface
        >>> surf = Surface.simulate_surface('icosphere', nsub=4, maps=None)
        >>> parc = AnnotParcellation.simulate_annotation(
        ...     surf,
        ...     n_regions=3,
        ...     region_names=['frontal', 'parietal', 'occipital'],
        ...     colors=['#e41a1c', '#377eb8', '#4daf4a'],
        ...     seed=0,
        ... )
        >>> parc.regnames
        ['frontal', 'parietal', 'occipital']
        >>>
        >>> # Attach it to the surface and save it
        >>> surf.load_annotation(parc, 'simulated')
        >>> parc.save_annotation('/tmp/lh.simulated.annot')     # doctest: +SKIP
        """

        # Imported here, and not at the top of the module, because surfacetools
        # imports this module
        from . import surfacetools as cltsurf

        # ------------------------------------------------------------------ #
        # Resolve the surface
        # ------------------------------------------------------------------ #
        if surface is None:
            surf = cltsurf.Surface.simulate_surface()

        else:
            if isinstance(surface, (str, Path)):
                surf = cltsurf.Surface(str(surface))

            elif isinstance(surface, cltsurf.Surface):
                surf = surface

            elif isinstance(surface, pv.PolyData):
                surf = cltsurf.Surface(surface)

            else:
                raise ValueError(
                    "surface must be a path to a surface file or a Surface object, "
                    f"got {type(surface).__name__}"
                )

        if not surf.is_loaded():
            raise ValueError("The supplied surface does not contain any geometry")

        vertices = np.asarray(surf.get_vertices(), dtype=np.float64)
        n_vertices = len(vertices)

        n_regions = int(n_regions)
        if not 1 <= n_regions <= n_vertices:
            raise ValueError(
                f"n_regions must be between 1 and the number of vertices "
                f"({n_vertices}), got {n_regions}"
            )

        rng = np.random.default_rng(seed)

        # ------------------------------------------------------------------ #
        # Spread the seeds over the surface by farthest point sampling
        # ------------------------------------------------------------------ #
        seeds = np.empty(n_regions, dtype=np.int64)
        seeds[0] = int(rng.integers(n_vertices))

        if n_regions > 1:
            distances = np.linalg.norm(vertices - vertices[seeds[0]], axis=1)

            for index in range(1, n_regions):
                seeds[index] = int(np.argmax(distances))
                distances = np.minimum(
                    distances,
                    np.linalg.norm(vertices - vertices[seeds[index]], axis=1),
                )

            # A mesh with repeated vertex coordinates can return the same seed
            # twice, which would leave a region empty
            unique_seeds = np.unique(seeds)
            if unique_seeds.size < n_regions:
                available = np.setdiff1d(np.arange(n_vertices), unique_seeds)
                seeds = np.concatenate(
                    [
                        unique_seeds,
                        rng.choice(
                            available, n_regions - unique_seeds.size, replace=False
                        ),
                    ]
                )

        # ------------------------------------------------------------------ #
        # Grow every region simultaneously along the edges of the mesh
        # ------------------------------------------------------------------ #
        edges = surf.get_edges()
        sources = np.concatenate([edges[:, 0], edges[:, 1]])
        targets = np.concatenate([edges[:, 1], edges[:, 0]])

        labels = np.full(n_vertices, -1, dtype=np.int64)
        labels[seeds] = np.arange(n_regions)

        while np.any(labels < 0):
            # Edges going from an already labeled vertex to an unlabeled one
            growing = (labels[sources] >= 0) & (labels[targets] < 0)

            if not np.any(growing):
                # Remaining vertices belong to components without any seed
                break

            labels[targets[growing]] = labels[sources[growing]]

        # Assign whatever is left to the closest seed
        unlabeled = np.flatnonzero(labels < 0)
        if unlabeled.size > 0:
            closest = np.full(unlabeled.size, np.inf)

            for index in range(n_regions):
                distances = np.linalg.norm(
                    vertices[unlabeled] - vertices[seeds[index]], axis=1
                )
                is_closer = distances < closest
                closest[is_closer] = distances[is_closer]
                labels[unlabeled[is_closer]] = index

        # ------------------------------------------------------------------ #
        # Resolve the region names and the region colors
        # ------------------------------------------------------------------ #
        if region_names is not None:
            if isinstance(region_names, str):
                region_names = [region_names]

            region_names = list(region_names)

            if len(region_names) != n_regions:
                warnings.warn(
                    f"{len(region_names)} region names were supplied for "
                    f"{n_regions} regions. Generating the names automatically.",
                    stacklevel=2,
                )
                region_names = None

        if region_names is None:
            region_names = cltmisc.create_names_from_indices(
                np.arange(1, n_regions + 1),
                padding=max(len(str(n_regions)), 3),
            )

        if colors is not None:
            if len(colors) != n_regions:
                warnings.warn(
                    f"{len(colors)} colors were supplied for {n_regions} regions. "
                    "Generating the colors automatically.",
                    stacklevel=2,
                )
                colors = None

        if colors is None:
            colors = cltcol.create_distinguishable_colors(n_regions, random_seed=seed)

        # FreeSurfer identifies a region by the packed RGB value of its color, so
        # two regions sharing a color would collapse into a single one
        regtable = cltcol.colors_to_table(colors, alpha_values=0).astype(np.int32)

        if np.unique(regtable[:, 4]).size != n_regions:
            raise ValueError(
                "The supplied colors must all be different: FreeSurfer identifies "
                "a region by the packed RGB value of its color"
            )

        # ------------------------------------------------------------------ #
        # Assemble the parcellation
        # ------------------------------------------------------------------ #
        if hemi is None:
            hemi = getattr(surf, "hemi", None) or "lh"

        codes = regtable[labels, 4].astype(np.int32)

        parc = cls()
        parc.create_from_data(
            codes=codes,
            regtable=regtable,
            regnames=region_names,
            annot_id=annot_id,
            hemi=hemi,
        )

        return parc

    ####################################################################################################
    def save_annotation(self, out_file: str = None, overwrite: bool = True):
        """
        Save the annotation to a FreeSurfer .annot file.

        Parameters
        ----------
        out_file : str, optional
            Output annotation file. Missing folders are created. If None, the file
            the annotation was loaded from is used.

        overwrite : bool, optional
            Replace the file if it exists. If False, a ValueError is raised.
            Default is True.

        Raises
        ------
        ValueError
            If out_file is None and the annotation has no associated file, or if
            the file exists and overwrite is False.
        """

        if out_file is None:
            if self.path is None or self.name is None:
                raise ValueError(
                    "The annotation has no associated file. Please provide out_file."
                )
            out_file = os.path.join(self.path, self.name)

        # If the directory does not exist then create it
        temp_dir = os.path.dirname(out_file)
        if temp_dir and not os.path.exists(temp_dir):
            os.makedirs(temp_dir)

        if os.path.exists(out_file) and not overwrite:
            raise ValueError(
                "The annotation file already exists. Set overwrite to True to overwrite it."
            )
        elif os.path.exists(out_file) and overwrite:
            os.remove(out_file)

        # Restructuring the codes to consecutive numbers
        new_codes = np.full_like(self.codes, -1, dtype=int)  # Specify dtype=int
        for i, code in enumerate(self.regtable[:, 4]):
            new_codes[self.codes == code] = i

        # Save the annotation file
        nib.freesurfer.io.write_annot(out_file, new_codes, self.regtable, self.regnames)

    ####################################################################################################
    def get_info_from_name(self, region_name: str) -> dict | None:
        """
        Retrieve information about a parcellation region by its name.

        Parameters
        ----------
        region_name : str
            The name of the region to look up.

        Returns
        -------
        dict or None
            A dictionary of the form::

                {region_name: {'id': int, 'color': np.ndarray, 'n_vertices': int}}

            where 'color' is an RGB array (shape (3,)) and 'n_vertices' is the
            number of surface vertices assigned to the region.
            Returns None if the name is not found or the input type is invalid.

        Raises
        ------
        TypeError
            If region_name is not a string.

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/bert/label/lh.aparc.annot')
        >>> info = annot.get_info_from_name('bankssts')
        >>> print(info)
        {'bankssts': {'id': 2647065, 'color': array([25, 100, 40]), 'n_vertices': 2137}}
        """
        if not isinstance(region_name, str):
            raise TypeError(
                f"region_name must be a str, got {type(region_name).__name__!r}."
            )

        if region_name not in self.regnames:
            print(f"Region '{region_name}' not found in the annotation.")
            return None

        idx = self.regnames.index(region_name)
        reg_id = self.regtable[idx, 4]
        reg_color = self.regtable[idx, :3]
        n_vertices = int((self.codes == reg_id).sum())

        return {
            region_name: {
                "id": int(reg_id),
                "color": reg_color,
                "n_vertices": n_vertices,
            }
        }

    #####################################################################################################
    def get_info_from_id(self, region_id: int) -> dict | None:
        """
        Retrieve information about a parcellation region by its integer ID.

        Parameters
        ----------
        region_id : int
            The integer ID of the region to look up (typically stored in column 4
            of the regtable).

        Returns
        -------
        dict or None
            A dictionary of the form::

                {region_name: {'id': int, 'color': np.ndarray, 'n_vertices': int}}

            where 'color' is an RGB array (shape (3,)) and 'n_vertices' is the
            number of surface vertices assigned to the region.
            Returns None if the ID is not found or the input type is invalid.

        Raises
        ------
        TypeError
            If region_id is not an integer (or numpy integer).

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/bert/label/lh.aparc.annot')
        >>> info = annot.get_info_from_id(2647065)
        >>> print(info)
        {'bankssts': {'id': 2647065, 'color': array([25, 100, 40]), 'n_vertices': 2137}}
        """
        if not isinstance(region_id, (int, np.integer)):
            raise TypeError(
                f"region_id must be an int, got {type(region_id).__name__!r}."
            )

        idx_arr = np.where(self.regtable[:, 4] == region_id)[0]
        if idx_arr.size == 0:
            print(f"Region with ID '{region_id}' not found in the annotation.")
            return None

        idx = idx_arr[0]
        region_name = self.regnames[idx]
        reg_color = self.regtable[idx, :3]
        n_vertices = int((self.codes == region_id).sum())

        return {
            region_name: {
                "id": int(region_id),
                "color": reg_color,
                "n_vertices": n_vertices,
            }
        }

    #####################################################################################################
    def get_regions_info(
        self,
        region_list=None,
        return_df: bool = False,
    ) -> list[dict] | pd.DataFrame | None:
        """
        Retrieve information about multiple parcellation regions.

        Accepts flexible input types for region_list and dispatches each element
        to get_info_from_name (for string items) or get_info_from_id (for integer
        items). Regions that cannot be resolved are skipped with a warning.

        Parameters
        ----------
        region_list : str | int | np.integer | list[str] | list[int] | np.ndarray, optional
            One or more region identifiers. Accepted forms:

            * A single region name (str).
            * A single region ID (int or np.integer).
            * A list of names (list[str]).
            * A list of IDs (list[int]).
            * A NumPy array of names (dtype str/object) or IDs (dtype int).
            * A mixed list of names and IDs is *not* supported; provide a
              homogeneous collection.

            If None, all regions available in the annotation are returned.

        return_df : bool, optional
            If True, returns the results as a pandas DataFrame. If False (default), returns a list of dictionaries.

        Returns
        -------
        list[dict] or pandas.DataFrame or None
            Results in the requested format, or None if no regions are available
            or region_list cannot be interpreted.

        Raises
        ------
        TypeError
            If region_list is not one of the accepted input types.
        ValueError
            If out_format is not ``'dict'`` or ``'dataframe'``.

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/bert/label/lh.aparc.annot')

        Return a list of dicts (default):

        >>> annot.get_regions_info(['bankssts', 'precentral'])

        Return a DataFrame:

        >>> annot.get_regions_info(['bankssts', 'precentral'], return_df=True)
        >>> annot.get_regions_info(np.array([2647065, 14423100]),  return_df=True)
        >>> annot.get_regions_info('bankssts',                     return_df=True)
        >>> annot.get_regions_info(2647065,                        return_df=True)

        Return all regions as a DataFrame:

        >>> annot.get_regions_info(return_df=True)
        """

        # --- Validate out_format ---------------------------------------------------
        if not isinstance(return_df, bool):
            raise TypeError(
                f"return_df must be a bool, got {type(return_df).__name__!r}."
            )

        # --- Default: use all regions in the annotation ---------------------------
        if region_list is None:
            region_list = (
                self.regnames
                if self.regnames is not None
                else self.regtable[:, 4].tolist() if self.regtable is not None else None
            )

        if region_list is None:
            print("No regions available in the annotation to retrieve information.")
            return None

        # --- Normalise input to a flat Python list --------------------------------
        if isinstance(region_list, np.ndarray):
            region_list = region_list.tolist()  # preserves dtype (str or int)
        elif isinstance(region_list, (str, int, np.integer)):
            region_list = [region_list]  # wrap scalar into a list
        elif not isinstance(region_list, list):
            raise TypeError(
                f"Unsupported type for region_list: {type(region_list).__name__!r}. "
                "Expected str, int, list, or np.ndarray."
            )

        # --- Resolve each item ----------------------------------------------------
        results = []
        for item in region_list:
            if isinstance(item, str):
                info = self.get_info_from_name(item)
            elif isinstance(item, (int, np.integer)):
                info = self.get_info_from_id(item)
            else:
                print(
                    f"Skipping item {item!r}: unsupported type {type(item).__name__!r}. "
                    "Each element must be a str (name) or int (ID)."
                )
                continue

            if info is not None:
                results.append(info)

        # --- Format output --------------------------------------------------------
        if return_df:
            rows = [
                {
                    "id": values["id"],
                    "name": name,
                    "color": cltcol.harmonize_colors(values["color"])[0],
                    "n_vertices": values["n_vertices"],
                }
                for entry in results
                for name, values in entry.items()
            ]
            return pd.DataFrame(rows, columns=["name", "id", "color", "n_vertices"])

        return results  # list of dicts, one per region

    #####################################################################################################
    def correct_vertexwise_parcellation(
        self,
        surf: str | Path,
        cortex_file: str | Path = None,
        min_cluster_size: int = None,
        fill: bool = True,
    ):
        """
        Correct a vertex-wise parcellation by relabelling small disconnected clusters.

        For each labelled region:

        - If multiple components exist, zero any non-largest component below the size threshold.
            - If only one component exists, zero the whole region if it's below the size threshold.
            - Isolated single vertices with no neighbours in the same region are always zeroed out regardless of the threshold.
            - After corrections, if ``fill`` is True, the unlabelled vertices are filled with the labels of their
              neighbours. If a cortex label is given, only the vertices inside it are filled; otherwise every vertex
              of the surface is filled.

        Parameters
        ----------
        surf : str, Path or Surface
            The surface the annotation is defined on (a file or a Surface object),
            used to extract the edges for the connectivity analysis.

        cortex_file : str or Path, optional
            Path to the cortex label file that limits which vertices are filled after the corrections. If None,
            every unlabelled vertex of the surface is filled.

        min_cluster_size : int, optional
            Minimum size (in vertices) for a cluster to be retained. Clusters smaller than this will be zeroed out. If None,
            all non-largest components will be zeroed regardless of size of the largest component. Default is None.

        fill : bool, optional
            If True, the vertices relabelled to 0 are filled with the labels of their neighbours after the
            corrections. If False, they are left at 0 and ``cortex_file`` is ignored. Default is True.

        Returns
        -------
        np.ndarray
            Vertex-wise codes of the corrected parcellation. The codes of the
            annotation are updated too.

        Notes
        -----
        - If min_cluster_size is None, all non-largest components will be zeroed regardless of size of the largest component.
        - Isolated single vertices with no neighbours in the same region are always zeroed out regardless of the threshold.

        Examples
        --------
        >>> codes = annot.correct_vertexwise_parcellation(surf_file, cortex_file=cortex_file, min_cluster_size=100)


        """

        from . import networktools as cltnet
        from . import surfacetools as cltsurf

        # Create a copy of the annotation object to modify
        annot_obj = copy.deepcopy(self)  # Avoid modifying the original object

        # ── 1. Load surface and extract edges ─────────────────────────────────────
        tmp_dir = None
        if isinstance(surf, (str, Path)):
            surface = cltsurf.Surface(str(surf))
            surf_file = str(surf)
        elif isinstance(surf, cltsurf.Surface):
            surface = surf
            surf_file = None
        else:
            raise TypeError(
                f"surf must be a path or a Surface object, got {type(surf).__name__}"
            )

        edges = surface.get_edges()  # shape (n_edges, 2)

        # ── 2. Iterate over every non-zero label ──────────────────────────────────
        unique_labels = np.unique(annot_obj.codes)
        unique_labels = unique_labels[unique_labels != 0]

        # For each label, find the edges where both vertices belong to that label, then find connected components of those edges.
        # If there are multiple components, zero out any component that is smaller than the size threshold (or all non-largest
        # components if no threshold is set).
        for label in unique_labels:
            global_indices = np.flatnonzero(annot_obj.codes == label)

            # Keep only edges where BOTH endpoints belong to this region
            in_region = np.isin(edges, global_indices)  # shape (n_edges, 2)
            both_in = np.all(in_region, axis=1)  # Bug fix: was >= 1
            edges_in_region = edges[both_in]  # shape (n_region_edges, 2)

            # Finding isolated vertices. The vertices that are in global_indices but are not in edges_in_region are
            # isolated vertices with no neighbours in the same region. These should be zeroed out.
            vertices_in_edges = np.unique(edges_in_region.flatten())
            isolated_vertices = np.setdiff1d(global_indices, vertices_in_edges)
            if len(isolated_vertices) > 0:
                annot_obj.codes[isolated_vertices] = 0

            if len(edges_in_region) == 0:
                # Isolated single vertex with no neighbours — always zero it
                annot_obj.codes[global_indices] = 0
                continue

            n_components, comp_labels, sizes = cltnet.edges_to_components(
                edges_in_region, verbose=False
            )

            if n_components == 1:
                # Single component: zero the whole region if too small
                if min_cluster_size is not None:
                    if sizes[0] < min_cluster_size:
                        annot_obj.codes[global_indices] = 0

            else:
                # Multiple components: zero any non-largest component below threshold
                # Component 0 is always the largest (guaranteed by edges_to_components)
                if min_cluster_size is not None:
                    for comp_id, size in sizes.items():
                        if size < min_cluster_size:
                            verts_to_zero = comp_labels[comp_labels[:, 1] == comp_id, 0]
                            annot_obj.codes[verts_to_zero] = 0
                else:
                    # Delete all non-largest components regardless of size
                    ind_2_delete = comp_labels[:, 1] != 0
                    verts_to_zero = comp_labels[ind_2_delete, 0]
                    annot_obj.codes[verts_to_zero] = 0

        # ── 3. Fill parcellation after corrections ────────────────────────────────
        # The cortex label only limits which vertices can be filled: without it,
        # every unlabelled vertex of the surface is filled.
        if fill:
            if surf_file is None:
                # fill_parcellation reads the surface from a file
                tmp_dir = tempfile.mkdtemp(prefix="surf_")
                surf_file = os.path.join(tmp_dir, "surface")
                surface.save_surface(surf_file, overwrite=True)
            try:
                annot_obj.fill_parcellation(
                    label_file=None if cortex_file is None else str(cortex_file),
                    surf_file=surf_file,
                )
            finally:
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        self.codes = annot_obj.codes
        return annot_obj.codes

    ####################################################################################################
    def fill_parcellation(
        self, label_file: str | None, surf_file: str, corr_annot: str = None
    ):
        """
        Correct the parcellation by refilling vertices from the cortex label file
        that do not have a label in the annotation file.

        This method iteratively fills unlabeled vertices (those with value -1 or 0)
        by assigning the most frequent label from their neighboring vertices. The
        algorithm focuses on boundary vertices - those at the edges of the
        parcellation - and continues until all vertices within the cortex have
        been assigned labels or no further progress can be made.

        Parameters
        ----------
        label_file : str or None
            Path to the cortex label file containing vertex indices that define
            the cortical surface. This file typically has a .label extension and
            is used to mask vertices to only those within the cortex. If None,
            every vertex of the surface can be filled.

        surf_file : str
            Path to the surface geometry file containing vertex coordinates and
            face connectivity information. This is typically a FreeSurfer surface
            file (e.g., lh.pial, rh.white) that defines the mesh topology.

        corr_annot : str, optional
            Path where the corrected annotation file should be saved. If None,
            the original annotation filename will be used. The directory will be
            created if it doesn't exist. Default is None.

        Returns
        -------
        corr_annot : str
            Path to the corrected annotation file that was saved.

        vert_lab : numpy.ndarray
            Array of vertex labels after correction, where each element corresponds
            to the label assigned to that vertex index.

        reg_ctable : numpy.ndarray
            Region color table containing RGB color values for each region in the
            parcellation.

        reg_names : list
            List of region names corresponding to each label in the parcellation.
            May include "unknown" as the first element if unlabeled vertices were
            initially present.

        Raises
        ------
        ValueError
            If the surface file does not exist. Both annotation and surface files
            are mandatory for the parcellation correction process.

        ValueError
            If the cortex label file does not exist. The cortex label file is
            required to define which vertices should be considered for labeling.

        Notes
        -----
        The algorithm works by:

        1. Loading surface geometry and cortex label information
        2. Identifying vertices with missing labels (value -1, converted to 0)
        3. Finding boundary faces that contain both labeled and unlabeled vertices
        4. Iteratively assigning labels to unlabeled boundary vertices based on
           the most frequent label among their neighbors
        5. Repeating until no more vertices can be labeled or all vertices are filled

        The method modifies the internal state of the annotation object and
        optionally saves the result to a file.

        Examples
        --------
        Basic usage with an annotation object:

        >>> # Assuming 'annot' is an annotation object
        >>> label_file = '/path/to/lh.cortex.label'
        >>> surf_file = '/path/to/lh.pial'
        >>> output_file = '/path/to/lh.corrected.annot'
        >>>
        >>> corrected_path, labels, ctable, names = annot.fill_parcellation(
        ...     label_file=label_file,
        ...     surf_file=surf_file,
        ...     corr_annot=output_file
        ... )
        >>>
        >>> print(f"Corrected annotation saved to: {corrected_path}")
        >>> print(f"Number of regions: {len(names)}")

        Usage without specifying output file (uses original filename):

        >>> corrected_path, labels, ctable, names = annot.fill_parcellation(
        ...     label_file=label_file,
        ...     surf_file=surf_file
        ... )

        See Also
        --------
        nibabel.freesurfer.read_geometry : For reading surface files
        nibabel.freesurfer.read_label : For reading label files
        save_annotation : For saving annotation files
        """

        # Auxiliary variables for the progress bar
        # LINE_UP = '\033[1A'
        # LINE_CLEAR = '\x1b[2K'

        # Get the vertices from the cortex label file that do not have a label in the annotation file

        # If the surface file does not exist, raise an error, otherwise load the surface
        if os.path.isfile(surf_file):
            vertices, faces = nib.freesurfer.read_geometry(surf_file)
        else:
            raise ValueError(
                "Surface file not found. Annotation, surface and cortex label files are mandatory to correct the parcellation."
            )

        # Without a cortex label every vertex of the surface can be filled. If the
        # given cortex label file does not exist, raise an error.
        if label_file is None:
            cortex_label = np.arange(len(vertices))
        elif os.path.isfile(label_file):
            cortex_label = nib.freesurfer.read_label(label_file)
        else:
            raise ValueError(
                "Cortex label file not found. Annotation, surface and cortex label files are mandatory to correct the parcellation."
            )

        vert_lab = self.codes
        # Find the indexes where vert_lab = -1
        tmp_ind = np.where(vert_lab == -1)[0]
        if tmp_ind.size > 0:
            addreg = True
            vert_lab[tmp_ind] = 0
        else:
            addreg = False

        reg_ctable = self.regtable
        reg_names = self.regnames

        vert_lab[cortex_label].astype(
            int
        )  # Vertices from the cortex label file that have a label in the annotation file

        bool_bound = vert_lab[faces] != 0

        # Boolean variable to check the faces that contain at least two vertices that are different from 0 and at least one vertex that is not 0 (Faces containing the boundary of the parcellation)
        bool_a = np.sum(bool_bound, axis=1) < 3
        bool_b = np.sum(bool_bound, axis=1) > 0
        bool_bound = bool_a & bool_b

        faces_bound = faces[bool_bound, :]
        bound_vert = np.ndarray.flatten(faces_bound)

        vert_lab_bound = vert_lab[bound_vert]

        # Delete from the array bound_vert the vertices that contain the vert_lab_bound different from 0
        bound_vert = np.delete(bound_vert, np.where(vert_lab_bound != 0)[0])
        bound_vert = np.unique(bound_vert)

        # Detect which vertices from bound_vert are in the  cortex_label array
        bound_vert = bound_vert[np.isin(bound_vert, cortex_label)]

        bound_vert_orig = np.zeros(len(bound_vert))
        # Create a while loop to fill the vertices that are in the boundary of the parcellation
        # The loop will end when the array bound_vert is empty or when bound_vert is equal bound_vert_orig

        # Detect if the array bound_vert is equal to bound_vert_orig
        bound = np.array_equal(bound_vert, bound_vert_orig)
        while len(bound_vert) > 0:

            if not bound:
                # it_count = it_count + 1
                # cad2print = "Interation number: {} - Vertices to fill: {}".format(
                #     it_count, len(bound_vert))
                # print(cad2print)
                # time.sleep(.5)
                # print(LINE_UP, end=LINE_CLEAR)

                bound_vert_orig = np.copy(bound_vert)
                temp_Tri = np.zeros((len(bound_vert), 100))
                for pos, i in enumerate(bound_vert):
                    # Get the neighbors of the vertex
                    neighbors = np.unique(faces[np.where(faces == i)[0], :])
                    neighbors = np.delete(neighbors, np.where(neighbors == i)[0])
                    temp_Tri[pos, 0 : len(neighbors)] = neighbors
                temp_Tri = temp_Tri.astype(int)
                index_zero = np.where(temp_Tri == 0)
                labels_Tri = vert_lab[temp_Tri]
                labels_Tri[index_zero] = 0

                for pos, i in enumerate(bound_vert):

                    # Get the labels of the neighbors
                    labels = labels_Tri[pos, :]
                    # Get the most frequent label different from 0
                    most_frequent_label = np.bincount(labels[labels != 0]).argmax()

                    # Assign the most frequent label to the vertex
                    vert_lab[i] = most_frequent_label

                vert_lab[cortex_label].astype(
                    int
                )  # Vertices from the cortex label file that have a label in the annotation file

                bool_bound = vert_lab[faces] != 0

                # Boolean variable to check the faces that contain at least one vertex that is 0 and at least one vertex that is not 0 (Faces containing the boundary of the parcellation)
                bool_a = np.sum(bool_bound, axis=1) < 3
                bool_b = np.sum(bool_bound, axis=1) > 0
                bool_bound = bool_a & bool_b

                faces_bound = faces[bool_bound, :]
                bound_vert = np.ndarray.flatten(faces_bound)

                vert_lab_bound = vert_lab[bound_vert]

                # Delete from the array bound_vert the vertices that contain the vert_lab_bound different from 0
                bound_vert = np.delete(bound_vert, np.where(vert_lab_bound != 0)[0])
                bound_vert = np.unique(bound_vert)

                # Detect which vertices from bound_vert are in the  cortex_label array
                bound_vert = bound_vert[np.isin(bound_vert, cortex_label)]

                bound = np.array_equal(bound_vert, bound_vert_orig)

        if addreg and len(reg_names) != len(np.unique(vert_lab)):
            reg_names = ["unknown"] + reg_names

        # Save the annotation file
        if corr_annot is not None:
            if os.path.isfile(corr_annot):
                os.remove(corr_annot)

            # Create folder if it does not exist
            os.makedirs(os.path.dirname(corr_annot), exist_ok=True)
            self.filename = corr_annot
            self.codes = vert_lab
            self.regtable = reg_ctable
            self.regnames = reg_names

            self.save_annotation(out_file=corr_annot)
        else:
            corr_annot = self.filename

        return corr_annot, vert_lab, reg_ctable, reg_names

    ####################################################################################################
    def export_to_tsv(
        self,
        prefix2add: str = None,
        reg_offset: int = 1000,
        hemi: str = "L",
        tsv_file: str | Path = None,
        output_format: str = None,
    ):
        """
        Export the parcellation table to a TSV file containing region information.

        Creates a comprehensive table with region indices, annotation IDs, parcellation IDs,
        names, and hexadecimal color codes. This is useful for creating lookup tables,
        documentation, or interfacing with other neuroimaging tools that require
        parcellation metadata in tabular format.

        Parameters
        ----------
        prefix2add : str, optional
            Prefix string to prepend to all region names. This is useful for
            distinguishing regions from different hemispheres (e.g., ``lh_`` or ``rh_``)
            or different atlases. If None, original region names are preserved.
            Default is None.

        reg_offset : int, optional
            Integer offset to add to the parcellation IDs. This helps avoid ID
            conflicts when combining multiple parcellations or when specific ID
            ranges are required. The offset is added to the indices of the regions.
            Default is 1000.

        hemi : str, optional
            Hemisphere identifier to include in the region names (e.g., 'L' or 'R').
            This is purely for naming purposes and does not affect the data. Default is 'L'.

        tsv_file : str or Path, optional
            Path where the TSV file should be saved. If provided, the DataFrame
            will be written to this file with tab separation. The parent directory
            will be created if it doesn't exist. If None, no file is saved and
            only the DataFrame is returned. Default is None.

        output_format : str, optional
            If set to "templateflow", the output DataFrame will follow the TemplateFlow
            parcellation table format, which includes only 'index', 'hemi', 'name', and 'color' columns.
            In this format, 'index' corresponds to the original annotation IDs, and 'name'
            includes the optional prefix. If None (default), the full format with 'index', 'annotid',
            'parcid', 'name', and 'color' is used.

        Returns
        -------
        tsv_df : pandas.DataFrame
            DataFrame containing the parcellation table with the following columns:

            - 'index': Index of each region. The unknown (background) region has the
              index 0 and the other regions are numbered from 1 in the order of the table
            - 'annotid': Original annotation IDs from the FreeSurfer annotation file
            - 'parcid': Parcellation IDs (index + reg_offset)
            - 'name': Region names, optionally prefixed
            - 'color': Hexadecimal color codes (e.g., '#FF0000' for red)

        tsv_file : str
            Path to the saved TSV file if tsv_file parameter was provided,
            otherwise returns the input tsv_file parameter (which may be None).

        Raises
        ------
        PermissionError
            If the specified directory for the TSV file cannot be created due to
            insufficient write permissions. The method will print an error message
            and exit the program.

        Notes
        -----
        The method processes the internal parcellation data as follows:

        1. Converts RGB color values to hexadecimal format using the first 3 columns
        of the region table
        2. Applies optional prefix to region names using a name correction function
        3. Creates the indices of the regions (0 for the unknown region, if any, and
        from 1 for the others) and applies the specified offset to parcellation IDs
        4. Combines all information into a structured DataFrame
        5. Optionally saves to TSV format with tab separation and no row indices

        The annotation IDs correspond to the original FreeSurfer annotation values,
        while parcellation IDs provide a more standardized numbering scheme.

        Examples
        --------
        Basic usage - return DataFrame only:

        >>> # Assuming 'annot' is an annotation object
        >>> df, filename = annot.export_to_tsv()
        >>> print(df.head())
            index  annotid  parcid           name     color
        0        0     1234    1000    unknown   #000000
        1        1     5678    1001    precentral #FF0000
        2        2     9012    1002    postcentral #00FF00

        Add prefix to region names:

        >>> df, filename = annot.export_to_tsv(prefix2add='lh_')
        >>> print(df['name'].head())
        0        lh_unknown
        1        lh_precentral
        2        lh_postcentral

        Save to file with custom offset:

        >>> output_file = '/path/to/parcellation_table.tsv'
        >>> df, saved_path = annot.export_to_tsv(
        ...     prefix2add='rh_',
        ...     reg_offset=2000,
        ...     tsv_file=output_file
        ... )
        >>> print(f"Table saved to: {saved_path}")
        >>> print(f"Parcellation IDs range: {df['parcid'].min()}-{df['parcid'].max()}")

        Create hemisphere-specific tables:

        >>> # Left hemisphere
        >>> lh_df, lh_file = lh_annot.export_to_tsv(
        ...     prefix2add='lh_',
        ...     reg_offset=1000,
        ...     tsv_file='lh_parcellation.tsv'
        ... )
        >>>
        >>> # Right hemisphere
        >>> rh_df, rh_file = rh_annot.export_to_tsv(
        ...     prefix2add='rh_',
        ...     reg_offset=2000,
        ...     tsv_file='rh_parcellation.tsv'
        ... )
        >>>
        >>> # Combine both hemispheres
        >>> combined_df = pd.concat([lh_df, rh_df], ignore_index=True)

        See Also
        --------
        pandas.DataFrame.to_csv : For saving DataFrames in various formats
        cltcol.multi_rgb2hex : For converting RGB values to hexadecimal
        cltcol.correct_names : For applying prefixes to region names
        """

        # Check that hemi has a valid value (L or R)
        if hemi not in ["L", "R"]:
            raise ValueError(f"Invalid value for hemi: {hemi!r}. Expected 'L' or 'R'.")

        # Creating the hexadecimal colors for the regions
        parc_hexcolor = cltcol.multi_rgb2hex(self.regtable[:, 0:3])

        # Creating the region names
        parc_names = self.regnames
        if prefix2add is not None:
            parc_names = cltmisc.correct_names(parc_names, prefix=prefix2add)

        # Selecting the Id in the annotation file
        annot_id = self.regtable[:, 4]

        # The unknown (background) region has the index 0 and the other regions are
        # numbered from 1 in the order of the table
        parc_index = np.zeros(len(parc_names), dtype=int)
        is_region = np.ones(len(parc_names), dtype=bool)
        background = [
            i
            for i, name in enumerate(self.regnames)
            if str(name).lower() == "unknown" or annot_id[i] == 0
        ]
        if background:
            is_region[background[0]] = False
        parc_index[is_region] = np.arange(1, is_region.sum() + 1)

        parc_id = reg_offset + parc_index

        # Creating the dictionary for the tsv files
        if output_format == "templateflow":
            tsv_df = pd.DataFrame(
                {
                    "index": np.asarray(annot_id),
                    "hemi": [hemi] * len(parc_names),
                    "name": parc_names,
                    "color": parc_hexcolor,
                }
            )
        else:
            tsv_df = pd.DataFrame(
                {
                    "index": np.asarray(parc_index),
                    "hemi": [hemi] * len(parc_names),
                    "annotid": np.asarray(annot_id),
                    "parcid": np.asarray(parc_id),
                    "name": parc_names,
                    "color": parc_hexcolor,
                }
            )

        # Save the tsv table
        if tsv_file is not None:
            if isinstance(tsv_file, Path):
                tsv_file = str(tsv_file)

            tsv_path = os.path.dirname(tsv_file)

            # Create the directory if it does not exist using the library Path
            tsv_path = Path(tsv_path)

            # If the directory does not exist create the directory and if it fails because it does not have write access send an error
            try:
                tsv_path.mkdir(parents=True, exist_ok=True)
            except PermissionError:
                print("The TemplateFlow directory does not have write access.")
                sys.exit()

            with open(tsv_file, "w+") as tsv_f:
                tsv_f.write(tsv_df.to_csv(sep="\t", index=False))

        return tsv_df, tsv_file

    ####################################################################################################
    def map_values(
        self,
        regional_values: str | pd.DataFrame | np.ndarray,
        is_dataframe: bool = False,
    ) -> np.ndarray | pd.DataFrame:
        """
        Map regional values to vertex-wise values using the parcellation codes and region table.

        This method transforms region-level data (e.g., statistical measures, anatomical
        properties, or functional metrics computed per brain region) into vertex-level
        data for surface visualization. Each vertex is assigned the value corresponding
        to its parcellation region, enabling surface-based visualization of regional data.

        Parameters
        ----------
        regional_values : str or pandas.DataFrame or numpy.ndarray
            Regional values to map to vertices. Can be provided in three formats:

            - **str**: Path to a text/CSV file containing regional values. The file
              should have one row per region matching the parcellation. Single column
              files are read as arrays, while multi-column CSV files can optionally
              be read with headers when is_dataframe=True.

            - **pandas.DataFrame**: DataFrame with one row per region and columns
              representing different measures. Must have numeric values and column
              names. The number of rows must match the number of regions in the
              parcellation.

            - **numpy.ndarray**: Array with shape (n_regions, n_measures) where
              n_regions matches the number of regions in the parcellation. Can be
              1D for single measures or 2D for multiple measures.

        is_dataframe : bool, optional
            Whether to read text files as DataFrames with column headers. Only
            applies when regional_values is a file path (str). If True, the first
            row is treated as column names and preserved in the output. If False,
            the file is read without headers. Default is False.

        Returns
        -------
        vertex_wise_values : numpy.ndarray or pandas.DataFrame
            Vertex-wise values mapped from the regional values. The output format
            depends on the input:

            - **numpy.ndarray**: Returned when input is a numpy array or a file
              read without headers (is_dataframe=False). Shape is (n_vertices,)
              for single measures or (n_vertices, n_measures) for multiple measures.

            - **pandas.DataFrame**: Returned when input is a DataFrame or a file
              read with headers (is_dataframe=True). Has one row per vertex and
              preserves original column names.

        Raises
        ------
        ValueError
            If the regional values file does not exist (when input is a file path).

        ValueError
            If the number of rows in regional_values does not match the number of
            regions in the parcellation. This ensures proper mapping between regions
            and values.

        ValueError
            If the DataFrame contains non-numeric values. All regional values must
            be numeric for proper mapping to vertices.

        ValueError
            If regional_values is not one of the supported types (str, DataFrame,
            or ndarray).

        Notes
        -----
        The mapping process works as follows:

        1. **Input validation**: Checks that the input format is supported and that
        dimensions match the parcellation structure.

        2. **Format standardization**: Converts all input types to numpy arrays
        while preserving column information when applicable.

        3. **Vertex assignment**: Uses the internal `region_to_vertexwise` function
        to assign each vertex the value from its corresponding region based on
        the parcellation codes.

        4. **Output formatting**: Returns data in the same structural format as the
        input (array vs DataFrame) to maintain consistency.

        The parcellation codes (self.codes) define which region each vertex belongs
        to, and the region table (self.regtable) provides the mapping structure.
        Vertices with undefined regions (typically background or unknown areas)
        may receive special handling depending on the implementation of
        `region_to_vertexwise`.

        Examples
        --------
        Map single measure from numpy array:

        >>> import numpy as np
        >>> # Regional thickness values for each region
        >>> thickness_values = np.array([2.5, 3.1, 2.8, 3.2, 2.9])  # 5 regions
        >>> vertex_values = annot.map_values(thickness_values)
        >>> print(f"Mapped {len(vertex_values)} vertices")
        >>> print(f"Value range: {vertex_values.min():.2f} - {vertex_values.max():.2f}")

        Map multiple measures from DataFrame:

        >>> import pandas as pd
        >>> # Multiple regional measures
        >>> regional_data = pd.DataFrame({
        ...     'thickness': [2.5, 3.1, 2.8, 3.2, 2.9],
        ...     'volume': [1200, 1500, 1100, 1400, 1300],
        ...     'surface_area': [850, 920, 780, 900, 840]
        ... })
        >>> vertex_df = annot.map_values(regional_data)
        >>> print(f"Output columns: {list(vertex_df.columns)}")
        >>> print(f"Vertex data shape: {vertex_df.shape}")

        Read from CSV file without headers:

        >>> # File contains single column of regional values
        >>> vertex_values = annot.map_values('regional_thickness.txt')
        >>> print(f"Mapped values type: {type(vertex_values)}")

        Read from CSV file with headers:

        >>> # File contains multiple columns with headers
        >>> vertex_df = annot.map_values(
        ...     'regional_measures.csv',
        ...     is_dataframe=True
        ... )
        >>> print(f"Preserved columns: {list(vertex_df.columns)}")

        Typical neuroimaging workflow:

        >>> # Load regional statistics from analysis
        >>> regional_stats = pd.read_csv('region_statistics.csv')
        >>>
        >>> # Map to surface for visualization
        >>> surface_data = annot.map_values(regional_stats)
        >>>
        >>> # Save for visualization software
        >>> if isinstance(surface_data, pd.DataFrame):
        ...     surface_data.to_csv('surface_values.csv', index=False)
        ... else:
        ...     np.savetxt('surface_values.txt', surface_data)

        Error handling example:

        >>> try:
        ...     # This will fail if dimensions don't match
        ...     wrong_size = np.array([1, 2, 3])  # Only 3 values for 5 regions
        ...     vertex_values = annot.map_values(wrong_size)
        ... except ValueError as e:
        ...     print(f"Dimension mismatch: {e}")

        See Also
        --------
        region_to_vertexwise : Underlying function that performs the mapping
        pandas.read_csv : For reading CSV files with various options
        numpy.loadtxt : Alternative for reading simple numeric files
        """

        # Check if the regional values are a file (txt or csv)
        if isinstance(regional_values, (str, Path)):
            regional_values = str(regional_values)
            # Check if the file exists
            if not os.path.exists(regional_values):
                raise ValueError("The regional values file does not exist")
            # Read the regional values as a pandas dataframe
            if is_dataframe:
                regional_values = pd.read_csv(
                    regional_values,
                    header=0,
                )
                col_names = regional_values.columns.tolist()
            else:
                regional_values = pd.read_csv(
                    regional_values,
                    header=None,
                )
                col_names = None
            regional_values = regional_values.to_numpy()

        elif isinstance(regional_values, pd.DataFrame):
            # Check if the number of rows matches the number of regions in the parcellation
            if regional_values.shape[0] != len(self.regtable):
                raise ValueError(
                    "The number of rows in the regional values does not match the number of regions in the parcellation"
                )
            else:
                # Check if the columns are numeric
                if not all(
                    pd.api.types.is_numeric_dtype(dtype)
                    for dtype in regional_values.dtypes
                ):
                    raise ValueError("The regional values should be numeric")
                else:
                    # Convert the pandas dataframe to a numpy array
                    col_names = regional_values.columns.tolist()
                    regional_values = regional_values.to_numpy()

        elif isinstance(regional_values, np.ndarray):
            col_names = None
            # Check if the number of rows matches the number of regions in the parcellation
            if regional_values.shape[0] != len(self.regtable):
                raise ValueError(
                    "The number of rows in the regional values does not match the number of regions in the parcellation"
                )
        else:
            raise ValueError(
                "The regional values should be a pandas dataframe, a numpy array or a txt file"
            )

        vertex_wise_values = region_to_vertexwise(
            regional_values, self.codes, self.regtable
        )

        if col_names is not None:
            # If the regional values are a pandas dataframe, then create a dictionary with the column names and the vertex wise values
            vertex_wise_values = pd.DataFrame(vertex_wise_values, columns=col_names)
        else:
            # If the regional values are a numpy array, then create a numpy array with the vertex wise values
            vertex_wise_values = np.array(vertex_wise_values)

        return vertex_wise_values

    ####################################################################################################
    def complete_table(
        self,
        prefix: str = None,
        inplace: bool = True,
        seed: int = None,
        verbose: bool = False,
    ) -> "AnnotParcellation":
        """
        Add a color table entry for every vertex code that is missing from the table.

        Vertex codes that have no entry in the region table (for example -1 or 0 for
        unlabeled vertices, or codes left behind after editing a parcellation) make
        the annotation inconsistent: those vertices have no name and no color, and
        they are lost when the annotation is saved. This method gives each missing
        code its own region:

        - If only one code is missing, it gets the color (250, 250, 250).
        - If several codes are missing, distinguishable colors are generated.

        In both cases the new colors are guaranteed not to be in the original table
        and to be different from each other. The new regions are named
        ``<prefix>-unknown_<number>`` (or ``unknown_<number>`` without prefix).

        Because FreeSurfer identifies a region by the packed RGB value of its color
        (``R + G*256 + B*65536``), the vertices of each missing code are relabeled
        with the packed value of their new color.

        Parameters
        ----------
        prefix : str, optional
            Prefix for the names of the new regions (e.g. 'ctx-lh'). If None, the
            names are 'unknown_1', 'unknown_2', ...

        inplace : bool, optional
            If True (default), the object is modified and returned. If False, a
            completed copy is returned and the object is left untouched.

        seed : int, optional
            Seed used to generate the colors when several codes are missing, for
            reproducible results.

        verbose : bool, optional
            If True, print the codes that were added to the table. Default is False.

        Returns
        -------
        AnnotParcellation
            The completed parcellation (``self`` when ``inplace`` is True).

        Raises
        ------
        ValueError
            If the object does not contain parcellation data.

        Examples
        --------
        >>> annot_parc = AnnotParcellation('/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot')
        >>> annot_parc.codes[:10] = -1                      # simulate unlabeled vertices
        >>> annot_parc.complete_table(prefix='ctx-lh', verbose=True)
        Added 1 missing code(s) to the color table:
          -1 -> ctx-lh-unknown_1  (250, 250, 250)  code 16448250
        >>> annot_parc.get_info(verbose=False)['labels_not_in_table']
        []
        """

        if not self.is_loaded() or self.regtable is None:
            raise ValueError("The AnnotParcellation object does not contain any data.")

        annot_obj = self if inplace else copy.deepcopy(self)

        codes = np.asarray(annot_obj.codes)
        regtable = np.asarray(annot_obj.regtable)
        regnames = list(annot_obj.regnames) if annot_obj.regnames is not None else []

        # ── 1. Detect the vertex codes that are not in the table ─────────────────
        table_codes = regtable[:, 4].astype(np.int64)
        vertex_codes = np.unique(codes).astype(np.int64)
        missing_codes = np.setdiff1d(vertex_codes, table_codes)
        n_missing = len(missing_codes)

        if n_missing == 0:
            if verbose:
                print("All vertex codes are already in the color table.")
            return annot_obj

        # ── 2. Choose the new colors ─────────────────────────────────────────────
        def _pack(rgb):
            return int(rgb[0]) + int(rgb[1]) * 256 + int(rgb[2]) * 65536

        used_codes = set(table_codes.tolist())

        if n_missing == 1:
            candidates = np.array([[250, 250, 250]], dtype=np.int64)
        else:
            gen_table = cltcol.colors_to_table(
                cltcol.create_distinguishable_colors(n_missing, random_seed=seed),
                alpha_values=0,
            )
            candidates = np.asarray(gen_table)[:, :3].astype(np.int64)

        # Make every color unique, both against the original table and among the
        # new ones: on a collision, nudge the color until its packed code is free.
        # The vertex codes being replaced count as used too: a new region whose
        # code equals another missing code would merge two regions.
        used_codes.update(missing_codes.tolist())
        rng = np.random.default_rng(seed)
        new_rgbs = []
        for rgb in candidates:
            rgb = np.clip(rgb, 0, 255)
            while _pack(rgb) in used_codes:
                step = rng.integers(-3, 4, size=3)
                if not step.any():
                    step[rng.integers(3)] = 1
                rgb = np.clip(rgb + step, 0, 255)
            used_codes.add(_pack(rgb))
            new_rgbs.append(rgb)

        # ── 3. Names: <prefix>-unknown-<number>, never clashing with old names ───
        existing_names = set(regnames)
        new_names = []
        number = 1
        for _ in range(n_missing):
            while True:
                base = f"unknown_{number}"
                name = f"{prefix}-{base}" if prefix else base
                number += 1
                if name not in existing_names:
                    break
            new_names.append(name)
            existing_names.add(name)

        # ── 4. Relabel the vertices and extend the table ─────────────────────────
        new_codes = codes.astype(np.int64, copy=True)
        new_rows = []
        for old_code, rgb in zip(missing_codes, new_rgbs, strict=False):
            packed = _pack(rgb)
            new_codes[codes == old_code] = packed
            new_rows.append([rgb[0], rgb[1], rgb[2], 0, packed])

        annot_obj.codes = new_codes.astype(np.int32)
        annot_obj.regtable = np.vstack(
            [regtable.astype(np.int32), np.array(new_rows, dtype=np.int32)]
        )
        annot_obj.regnames = regnames + new_names

        if verbose:
            print(f"Added {n_missing} missing code(s) to the color table:")
            for old_code, name, row in zip(
                missing_codes, new_names, new_rows, strict=False
            ):
                print(
                    f"  {old_code} -> {name}  ({row[0]}, {row[1]}, {row[2]})  code {row[4]}"
                )

        return annot_obj

    ####################################################################################################
    @staticmethod
    def gii2annot(
        gii_file: str,
        annot_file: str = None,
    ) -> str:
        """
        Convert a GIFTI label file (.label.gii) to a FreeSurfer annotation file
        (.annot) using nibabel, without requiring a FreeSurfer installation.

        Parameters
        ----------
        gii_file : str
            Path to the input GIFTI label file. The file must contain at least one
            integer data array (the per-vertex label keys) and a populated
            ``LabelTable`` with RGBA colors and region names.

        annot_file : str, optional
            Path for the output FreeSurfer annotation file. If None, the output is
            placed in the same directory as the input with the ``.gii`` extension
            replaced by ``.annot``. Default is None.

        Returns
        -------
        annot_file : str
            Absolute path to the created ``.annot`` file.

        Raises
        ------
        ValueError
            If ``gii_file`` does not exist.
        ValueError
            If the GIFTI file contains no data arrays.
        ValueError
            If the GIFTI LabelTable is empty.

        Notes
        -----
        FreeSurfer annotation format
            Each vertex is assigned a packed integer code computed as
            ``R + G*256 + B*65536`` (alpha is ignored in the code but stored in
            the ctab). The ctab is an ``(n_regions, 5)`` int32 array whose columns
            are ``[R, G, B, A, code]``.

        GIFTI colour range
            nibabel exposes ``GiftiLabel`` RGBA attributes as floats in ``[0, 1]``.
            This method multiplies by 255 and rounds to obtain uint8 values. The
            alpha channel of a GIFTI label is an opacity, while FreeSurfer stores a
            transparency, so it is inverted (opaque labels get 0).

        Missing colours / names
            Labels whose RGBA values are ``None`` default to ``(0, 0, 0, 0)``, an
            opaque black.
            Labels whose ``label`` attribute is ``None`` receive the name
            ``"region_<key>"``.

        Examples
        --------
        >>> annot = AnnotParcellation.gii2annot(
        ...     gii_file='lh.Schaefer2018_400Parcels.label.gii'
        ... )
        >>> print(annot)          # lh.Schaefer2018_400Parcels.label.annot

        >>> annot = AnnotParcellation.gii2annot(
        ...     gii_file='/path/to/rh.custom.label.gii',
        ...     annot_file='/output/rh.custom.annot',
        ... )

        See Also
        --------
        annot2gii : Reverse conversion from ``.annot`` to GIFTI format.
        """

        # ------------------------------------------------------------------ #
        #  Input validation                                                    #
        # ------------------------------------------------------------------ #
        if not os.path.exists(gii_file):
            raise ValueError(f"The GIFTI file does not exist: {gii_file}")

        img = nib.load(gii_file)

        if not img.darrays:
            raise ValueError("The GIFTI file contains no data arrays.")

        label_table = img.labeltable.labels
        if not label_table:
            raise ValueError(
                "The GIFTI LabelTable is empty. Cannot build a colour table."
            )

        # ------------------------------------------------------------------ #
        #  Build ctab (n_regions × 5) and names list from the LabelTable      #
        # ------------------------------------------------------------------ #
        def _to_uint8(value, default: int = 0) -> int:
            return int(round(value * 255)) if value is not None else default

        ctab_rows: list[list[int]] = []
        names: list[bytes] = []
        key_to_row: dict[int, int] = {}  # GIFTI key  →  ctab row index

        for row_idx, lbl in enumerate(label_table):
            r = _to_uint8(lbl.red, default=0)
            g = _to_uint8(lbl.green, default=0)
            b = _to_uint8(lbl.blue, default=0)
            a = 255 - _to_uint8(lbl.alpha, default=255)
            code = r + g * 256 + b * 65536

            key_to_row[int(lbl.key)] = row_idx  # <-- row index, not code

            ctab_rows.append([r, g, b, a, code])
            region_name = lbl.label if lbl.label is not None else f"region_{lbl.key}"
            names.append(
                region_name.encode() if isinstance(region_name, str) else region_name
            )

        ctab = np.array(ctab_rows, dtype=np.int32)

        # ------------------------------------------------------------------ #
        #  Map per-vertex GIFTI keys → ctab row indices  (not packed codes)   #
        # ------------------------------------------------------------------ #
        vertex_keys = img.darrays[0].data.astype(np.int32)
        vertex_labels = np.vectorize(
            lambda k: key_to_row.get(int(k), 0), otypes=[np.int32]
        )(vertex_keys)

        # ------------------------------------------------------------------ #
        #  Resolve output path and write                                       #
        # ------------------------------------------------------------------ #
        if annot_file is None:
            basename = os.path.basename(gii_file)
            # Handle both .label.gii and plain .gii suffixes
            for suffix in (".label.gii", ".gii"):
                if basename.endswith(suffix):
                    basename = basename[: -len(suffix)] + ".annot"
                    break
            annot_file = os.path.join(os.path.dirname(gii_file), basename)

        nib.freesurfer.io.write_annot(annot_file, vertex_labels, ctab, names)

        return annot_file

    ####################################################################################################
    @staticmethod
    def annot2gii(
        annot_file: "str | Path | AnnotParcellation",
        gii_file: str | Path = None,
        complete_table: bool = False,
        overwrite: bool = True,
    ) -> str:
        """
        Convert a FreeSurfer annotation to a GIFTI label file (.label.gii) using
        nibabel, without requiring a FreeSurfer installation.

        Parameters
        ----------
        annot_file : str, Path or AnnotParcellation
            Annotation to convert. It can be the path to a FreeSurfer .annot file
            or an AnnotParcellation object (for example one created in memory with
            ``simulate_annotation``, ``create_from_data`` or ``group_into_lobes``).

        gii_file : str or Path, optional
            Path of the output GIFTI label file. If None, the output is written next
            to the annotation file with the ``.annot`` extension replaced by
            ``.label.gii``. When ``annot`` is an AnnotParcellation that was never
            saved to disk (no filename), ``gii_file`` is required.

        complete_table : bool, optional
            If True, the annotation's color table is completed before conversion.
            Default is False. Missing entries in the color table will be filled if this is set to True.

        overwrite : bool, optional
            Overwrite ``gii_file`` if it already exists. Default is True.

        Returns
        -------
        gii_file : str
            Path to the created ``.label.gii`` file.

        Raises
        ------
        TypeError
            If ``annot`` is not a str, Path or AnnotParcellation.
        ValueError
            If the annotation file does not exist, the AnnotParcellation object holds
            no data, or no output path can be derived.
        FileExistsError
            If ``gii_file`` exists and ``overwrite`` is False.

        Notes
        -----
        Label keys
            Each region of the color table gets the key equal to its row index, so
            the file can be converted back with :meth:`gii2annot`. Vertices whose
            code is not present in the color table (e.g. -1 or 0 for unlabeled
            vertices) receive an extra label called 'unknown', with a transparent
            color, and a warning is issued.

        Hemisphere
            If the hemisphere is known ('lh' or 'rh'), the data array is tagged with
            the ``AnatomicalStructurePrimary`` metadata (CortexLeft / CortexRight)
            used by Connectome Workbench.

        GIFTI colour range
            ``GiftiLabel`` RGBA attributes are floats in ``[0, 1]``; the uint8 ctab
            values are divided by 255.

        Examples
        --------
        From a file:

        >>> gii = AnnotParcellation.annot2gii('lh.aparc.annot')
        >>> print(gii)            # lh.aparc.label.gii

        From an AnnotParcellation object:

        >>> annot_parc = AnnotParcellation('/path/to/rh.aparc.a2009s.annot')
        >>> gii = AnnotParcellation.annot2gii(annot_parc, gii_file='/tmp/rh.destrieux.label.gii')

        From an object that only exists in memory:

        >>> lobar_parc = annot_parc.group_into_lobes(grouping='desikan')
        >>> gii = AnnotParcellation.annot2gii(lobar_parc, gii_file='/tmp/rh.lobes.label.gii')

        Called from an instance, the object must still be passed explicitly:

        >>> gii = annot_parc.annot2gii(annot_parc, gii_file='/tmp/rh.aparc.label.gii')

        See Also
        --------
        gii2annot : Reverse conversion from GIFTI to ``.annot`` format.
        """

        # ------------------------------------------------------------------ #
        #  Resolve the input as an AnnotParcellation object                  #
        # ------------------------------------------------------------------ #
        if isinstance(annot_file, (str, Path)):
            if not os.path.isfile(str(annot_file)):
                raise ValueError(f"The annotation file does not exist: {annot_file}")
            # load_from_file reads with orig_ids=True, so codes are packed RGB values
            annot_obj = AnnotParcellation(parc_file=str(annot_file))

        elif isinstance(annot_file, AnnotParcellation):
            if not annot_file.is_loaded() or annot_file.regtable is None:
                raise ValueError(
                    "The AnnotParcellation object does not contain any data."
                )
            annot_obj = annot_file

        else:
            raise TypeError(
                "annot_file must be a path (str or Path) or an AnnotParcellation object, "
                f"got {type(annot_file).__name__}"
            )

        # Give every vertex code a table entry, without modifying the caller's object
        if complete_table:
            annot_obj = annot_obj.complete_table(inplace=False)

        vertex_codes = np.asarray(annot_obj.codes).ravel()
        ctab = np.asarray(annot_obj.regtable)
        names = [
            str(n) for n in annot_obj.regnames
        ]  # load_from_file already decodes bytes
        hemi = annot_obj.hemi
        src_file = annot_obj.filename

        # ------------------------------------------------------------------ #
        #  Resolve the output path                                           #
        # ------------------------------------------------------------------ #
        if gii_file is None:
            if src_file is None:
                raise ValueError(
                    "The AnnotParcellation object has no associated file. "
                    "Please provide gii_file."
                )
            base = os.path.basename(src_file)
            base = (
                base[: -len(".annot")]
                if base.endswith(".annot")
                else os.path.splitext(base)[0]
            )
            gii_file = os.path.join(os.path.dirname(src_file), base + ".label.gii")

        gii_file = str(gii_file)
        if os.path.exists(gii_file) and not overwrite:
            raise FileExistsError(
                f"{gii_file} already exists. Use overwrite=True to replace it."
            )

        out_dir = os.path.dirname(gii_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # ------------------------------------------------------------------ #
        #  Build the GIFTI label table (key = ctab row index)                #
        # ------------------------------------------------------------------ #
        label_table = nib.gifti.GiftiLabelTable()
        code_to_key = {}

        for key, (row, name) in enumerate(zip(ctab, names, strict=False)):
            r, g, b, a, code = (int(v) for v in row[:5])
            code_to_key[code] = key

            lbl = nib.gifti.GiftiLabel(
                key=key,
                red=r / 255.0,
                green=g / 255.0,
                blue=b / 255.0,
                alpha=1.0 - a / 255.0,  # FreeSurfer stores transparency, GIFTI opacity
            )
            lbl.label = name
            label_table.labels.append(lbl)

        # ------------------------------------------------------------------ #
        #  Map per-vertex packed codes to label keys                         #
        # ------------------------------------------------------------------ #
        vertex_keys = np.full(vertex_codes.shape, -1, dtype=np.int32)
        for code, key in code_to_key.items():
            vertex_keys[vertex_codes == code] = key

        unmatched = vertex_keys < 0
        if np.any(unmatched):
            # Reuse an existing 'unknown' region if the table has one
            lower_names = [n.lower() for n in names]
            if "unknown" in lower_names:
                unknown_key = lower_names.index("unknown")
            else:
                unknown_key = len(ctab)
                lbl = nib.gifti.GiftiLabel(
                    key=unknown_key, red=0.0, green=0.0, blue=0.0, alpha=0.0
                )
                lbl.label = "unknown"
                label_table.labels.append(lbl)

            warnings.warn(
                f"{int(unmatched.sum())} vertices have codes that are not in the color "
                f"table. They are labeled as 'unknown' (key {unknown_key}).",
                stacklevel=2,
            )
            vertex_keys[unmatched] = unknown_key

        # ------------------------------------------------------------------ #
        #  Build the GIFTI image and save it                                 #
        # ------------------------------------------------------------------ #
        meta = {}
        if hemi in ("lh", "rh"):
            meta["AnatomicalStructurePrimary"] = (
                "CortexLeft" if hemi == "lh" else "CortexRight"
            )

        darray = nib.gifti.GiftiDataArray(
            data=vertex_keys,
            intent=nib.nifti1.intent_codes["NIFTI_INTENT_LABEL"],
            datatype="NIFTI_TYPE_INT32",
            meta=nib.gifti.GiftiMetaData(meta),
        )

        img = nib.gifti.GiftiImage(darrays=[darray], labeltable=label_table)
        nib.save(img, gii_file)

        return gii_file

    ####################################################################################################
    @staticmethod
    def gcs2annot(
        gcs_file: str | Path,
        annot_file: str | Path = None,
        freesurfer_dir: str | Path = None,
        ref_id: str = "fsaverage",
        cont_tech: str = "local",
        cont_image: str | Path = None,
    ):
        """
        Convert FreeSurfer GCS (Gaussian Classifier Surface) files to annotation files.

        This method applies a trained GCS classifier to generate subject-specific
        parcellations. GCS files contain statistical models trained on manual
        parcellations that can be applied to new subjects to automatically generate
        anatomically consistent region labels.

        Parameters
        ----------
        gcs_file : str or Path
            Path to the input GCS classifier file. These files contain trained
            Gaussian classifiers for automatic parcellation (e.g., aparc.gcs,
            aparc.a2009s.gcs). The hemisphere is automatically detected from
            the filename.

        annot_file : str or Path, optional
            Path for the output annotation file. If None, the output file is
            created in the same directory as the GCS file with the extension
            changed from .gcs to .annot. Default is None.

        freesurfer_dir : str or Path, optional
            Path to the FreeSurfer subjects directory containing the reference
            subject data. If None, uses the SUBJECTS_DIR environment variable.
            The directory will be created if it doesn't exist. Default is None.

        ref_id : str, optional
            Subject ID of the reference subject containing the surface files
            needed for classification (sphere.reg, cortex.label, aseg.mgz).
            Typically 'fsaverage' for standard space analysis. Default is 'fsaverage'.

        cont_tech : str, optional
            Container technology for running FreeSurfer commands. Options include
            'local' (run directly), 'singularity', 'docker', or other supported
            containerization methods. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerized execution.
            Required when cont_tech is not 'local'. Should specify the FreeSurfer
            container image (e.g., 'freesurfer/freesurfer:7.2.0'). Default is None.

        Returns
        -------
        annot_file : str
            Path to the created annotation file containing the classified
            parcellation labels.

        Raises
        ------
        ValueError
            If the input GCS file does not exist.

        ValueError
            If neither freesurfer_dir is provided nor SUBJECTS_DIR environment
            variable is set, and FREESURFER_HOME is also not available.

        RuntimeError
            If mris_ca_label fails or does not create the annotation file.

        Notes
        -----
        This method uses FreeSurfer's `mris_ca_label` command to apply the GCS
        classifier. The command structure is:

        .. code-block:: bash

            mris_ca_label -l cortex.label -aseg aseg.mgz subject_id hemisphere \\
                        sphere.reg classifier.gcs output.annot

        The classification process requires several FreeSurfer files from the
        reference subject:

        - **cortex.label**: Defines the cortical vertices to be labeled
        - **aseg.mgz**: Volumetric segmentation for spatial context
        - **sphere.reg**: Spherical surface registration for spatial normalization

        The method automatically manages the FreeSurfer environment by setting
        the SUBJECTS_DIR variable and ensuring the necessary directory structure
        exists. The hemisphere is detected from the GCS filename.

        GCS-based parcellation is particularly useful for:

        - Applying consistent parcellation schemes across subjects
        - Automated processing pipelines
        - Reproducing published parcellation protocols
        - Cross-study standardization

        Examples
        --------
        Basic GCS application with default settings:

        >>> # Apply Desikan-Killiany parcellation
        >>> gcs_file = '/path/to/lh.aparc.gcs'
        >>> annot_file = AnnotParcellation.gcs2annot(gcs_file)
        >>> print(f"Created parcellation: {annot_file}")

        Specify custom FreeSurfer directory:

        >>> # Use custom subjects directory
        >>> gcs_file = '/atlases/rh.aparc.a2009s.gcs'
        >>> fs_dir = '/data/freesurfer_subjects'
        >>>
        >>> result = AnnotParcellation.gcs2annot(
        ...     gcs_file=gcs_file,
        ...     freesurfer_dir=fs_dir,
        ...     ref_id='fsaverage'
        ... )

        Apply to individual subject space:

        >>> # Use subject-specific reference
        >>> gcs_file = '/atlases/lh.aparc.gcs'
        >>> output_file = '/subjects/sub001/label/lh.aparc.annot'
        >>>
        >>> annot_file = AnnotParcellation.gcs2annot(
        ...     gcs_file=gcs_file,
        ...     annot_file=output_file,
        ...     ref_id='sub001'  # Use subject's own surfaces
        ... )

        Using Docker for processing:

        >>> # Run classification in container
        >>> result = AnnotParcellation.gcs2annot(
        ...     gcs_file='parcellation.gcs',
        ...     freesurfer_dir='/data/subjects',
        ...     cont_tech='docker',
        ...     cont_image='freesurfer/freesurfer:7.2.0'
        ... )

        Batch processing multiple GCS files:

        >>> import glob
        >>> gcs_files = glob.glob('/atlases/*.gcs')
        >>>
        >>> for gcs_file in gcs_files:
        ...     output_dir = '/parcellations'
        ...     basename = os.path.basename(gcs_file).replace('.gcs', '.annot')
        ...     output_file = os.path.join(output_dir, basename)
        ...
        ...     AnnotParcellation.gcs2annot(
        ...         gcs_file=gcs_file,
        ...         annot_file=output_file,
        ...         freesurfer_dir='/data/freesurfer'
        ...     )

        See Also
        --------
        mris_ca_label : FreeSurfer command for applying GCS classifiers
        gii2annot : Convert GIFTI parcellations to annotation format
        annot2gii : Convert annotations to GIFTI format
        """

        if isinstance(gcs_file, Path):
            gcs_file = str(gcs_file)

        if not os.path.exists(gcs_file):
            raise ValueError("The gcs file does not exist")

        # Set the FreeSurfer directory
        if freesurfer_dir is not None:
            if isinstance(freesurfer_dir, Path):
                freesurfer_dir = str(freesurfer_dir)

            if not os.path.isdir(freesurfer_dir):

                # Create the directory if it does not exist
                freesurfer_dir = Path(freesurfer_dir)
                freesurfer_dir.mkdir(parents=True, exist_ok=True)
                os.environ["SUBJECTS_DIR"] = str(freesurfer_dir)

        else:
            if "SUBJECTS_DIR" not in os.environ:
                raise ValueError(
                    "The FreeSurfer directory must be set in the environment variables or passed as an argument"
                )
            else:
                freesurfer_dir = os.environ["SUBJECTS_DIR"]

                if not os.path.isdir(freesurfer_dir):

                    # Create the directory if it does not exist
                    freesurfer_dir = Path(freesurfer_dir)
                    freesurfer_dir.mkdir(parents=True, exist_ok=True)

        freesurfer_dir = str(freesurfer_dir)

        if not os.path.isdir(freesurfer_dir):

            # Take the default FreeSurfer directory
            if "FREESURFER_HOME" in os.environ:
                freesurfer_dir = os.path.join(os.environ["FREESURFER_HOME"], "subjects")
                ref_id = "fsaverage"
            else:
                raise ValueError(
                    "The FreeSurfer directory must be set in the environment variables or passed as an argument"
                )

        # Set freesurfer directory as subjects directory
        os.environ["SUBJECTS_DIR"] = freesurfer_dir

        hemi_cad = detect_hemi(gcs_file)

        if annot_file is None:
            annot_file = os.path.join(
                os.path.dirname(gcs_file),
                os.path.basename(gcs_file).replace(".gcs", ".annot"),
            )
        else:
            if isinstance(annot_file, Path):
                annot_file = str(annot_file)

        ctx_label = os.path.join(
            freesurfer_dir, ref_id, "label", hemi_cad + ".cortex.label"
        )
        aseg_presurf = os.path.join(freesurfer_dir, ref_id, "mri", "aseg.mgz")
        sphere_reg = os.path.join(
            freesurfer_dir, ref_id, "surf", hemi_cad + ".sphere.reg"
        )

        cmd_bashargs = [
            "mris_ca_label",
            "-l",
            ctx_label,
            "-aseg",
            aseg_presurf,
            ref_id,
            hemi_cad,
            sphere_reg,
            gcs_file,
            annot_file,
        ]

        cmd_cont = cltmisc.generate_container_command(
            cmd_bashargs, cont_tech, cont_image
        )  # Generating container command
        result = subprocess.run(
            cmd_cont, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )  # Running container command

        if result.returncode != 0 or not os.path.isfile(annot_file):
            raise RuntimeError(
                f"mris_ca_label failed (exit code {result.returncode}).\n{result.stdout}"
            )

        return annot_file

    ####################################################################################################
    def annot2gcs(
        self,
        gcs_file: str | Path = None,
        freesurfer_dir: str | Path = None,
        fssubj_id: str = None,
        hemi: str = None,
        cont_tech: str = "local",
        cont_image: str | Path = None,
    ) -> str:
        """
        Train a FreeSurfer GCS (Gaussian Classifier Surface) atlas from this annotation.

        The resulting GCS file can be applied to new subjects with :meth:`gcs2annot`
        to generate parcellations with the same regions.

        Parameters
        ----------
        gcs_file : str or Path, optional
            Output GCS file. If None, it is written next to the annotation file with
            the extension changed from .annot to .gcs.

        freesurfer_dir : str or Path, optional
            FreeSurfer subjects directory containing the training subject. If None,
            the SUBJECTS_DIR environment variable is used.

        fssubj_id : str
            ID of the FreeSurfer subject used for training. It must contain
            ``surf/<hemi>.sphere.reg``. Required.

        hemi : {'lh', 'rh'}, optional
            Hemisphere. If None, it is taken from the annotation (``self.hemi``).

        cont_tech : str, optional
            Container technology ('local', 'singularity', 'docker'). Default 'local'.

        cont_image : str or Path, optional
            Container image, required when ``cont_tech`` is not 'local'.

        Returns
        -------
        gcs_file : str
            Full path of the created GCS file.

        Raises
        ------
        ValueError
            If the subjects directory, the subject, its sphere.reg file, the
            hemisphere or the annotation file cannot be resolved.
        RuntimeError
            If mris_ca_train fails or does not create the GCS file.

        Notes
        -----
        SUBJECTS_DIR is passed only to the mris_ca_train process. The
        environment of the Python session is not modified.

        The command run is::

            mris_ca_train -n 2 -t <ctab> <hemi> sphere.reg <annot> <subject> <gcs>

        Examples
        --------
        >>> annot_parc = AnnotParcellation('/data/subjects/sub-01/label/lh.manual.annot')
        >>> gcs_file = annot_parc.annot2gcs(
        ...     gcs_file='/atlases/lh.manual.gcs',
        ...     freesurfer_dir='/data/subjects',
        ...     fssubj_id='sub-01',
        ... )

        See Also
        --------
        gcs2annot : Apply a GCS classifier to generate an annotation.
        """

        # ── 1. Resolve the subjects directory, the subject and the hemisphere ────
        if freesurfer_dir is None:
            freesurfer_dir = os.environ.get("SUBJECTS_DIR")
            if not freesurfer_dir:
                raise ValueError(
                    "The FreeSurfer subjects directory must be passed as freesurfer_dir "
                    "or set in the SUBJECTS_DIR environment variable."
                )
        freesurfer_dir = os.path.abspath(str(freesurfer_dir))

        if fssubj_id is None:
            raise ValueError("Please supply a valid subject ID (fssubj_id).")

        subject_dir = os.path.join(freesurfer_dir, fssubj_id)
        if not os.path.isdir(subject_dir):
            raise ValueError(
                f"The FreeSurfer subject directory does not exist: {subject_dir}"
            )

        if hemi is None:
            hemi = self.hemi
        if hemi not in ("lh", "rh"):
            raise ValueError(
                "The hemisphere could not be determined from the annotation. "
                "Please provide hemi='lh' or hemi='rh'."
            )

        sphere_reg = os.path.join(subject_dir, "surf", f"{hemi}.sphere.reg")
        if not os.path.isfile(sphere_reg):
            raise ValueError(f"The sphere.reg file does not exist: {sphere_reg}")

        if self.filename is None or not os.path.isfile(self.filename):
            raise ValueError(
                "The annotation must exist on disk to train a GCS. "
                "Save it first with save_annotation()."
            )
        annot_file = os.path.abspath(self.filename)

        # ── 2. Resolve the output file ───────────────────────────────────────────
        if gcs_file is None:
            base = os.path.basename(annot_file)
            base = (
                base[: -len(".annot")]
                if base.endswith(".annot")
                else os.path.splitext(base)[0]
            )
            gcs_file = os.path.join(os.path.dirname(annot_file), base + ".gcs")
        gcs_file = os.path.abspath(str(gcs_file))

        gcs_folder = os.path.dirname(gcs_file)
        os.makedirs(gcs_folder, exist_ok=True)

        # ── 3. Write the color table used by mris_ca_train ───────────────────────
        reg_colors = self.regtable[:, 0:3].astype(int)
        luttable = [
            f"{pos + 1:<4} {name:<40} {reg_colors[pos, 0]:>3} {reg_colors[pos, 1]:>3} "
            f"{reg_colors[pos, 2]:>3} {0:>3}"
            for pos, name in enumerate(self.regnames)
        ]

        ctab_file = os.path.join(
            gcs_folder, os.path.basename(gcs_file).replace(".gcs", "") + ".ctab"
        )
        with open(ctab_file, "w") as colorLUT_f:
            colorLUT_f.write("\n".join(luttable) + "\n")

        # ── 4. Run mris_ca_train with SUBJECTS_DIR set for this process only ─────
        cmd_bashargs = [
            "mris_ca_train",
            "-n",
            "2",
            "-t",
            ctab_file,
            hemi,
            "sphere.reg",
            annot_file,
            fssubj_id,
            gcs_file,
        ]
        cmd_cont = cltmisc.generate_container_command(
            cmd_bashargs, cont_tech, cont_image
        )

        env = os.environ.copy()
        env["SUBJECTS_DIR"] = freesurfer_dir

        try:
            result = subprocess.run(
                cmd_cont,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        finally:
            if os.path.isfile(ctab_file):
                os.remove(ctab_file)

        if result.returncode != 0 or not os.path.isfile(gcs_file):
            raise RuntimeError(
                f"mris_ca_train failed (exit code {result.returncode}).\n{result.stdout}"
            )

        return gcs_file

    ####################################################################################################
    def group_into_lobes(
        self,
        grouping: str = "desikan",
        lobes_json: str | Path = None,
        out_annot: str | Path = None,
        ctxprefix: str = None,
        overwrite: bool = False,
        unknown_color: str = "#fafafa",
        inplace: bool = False,
    ) -> "AnnotParcellation":
        """
        Group parcellation regions into anatomical lobes.

        Parameters
        ----------
        grouping : str, optional
            Name of the grouping scheme inside the JSON file (e.g. 'desikan',
            'desikan_w_cingulate'). Ignored if the JSON file directly contains a
            'lobes' key. Default is 'desikan'.

        lobes_json : str or Path, optional
            JSON file with the lobe definitions. If None, the default lobes.json
            shipped with clabtoolkit is used.

        out_annot : str or Path, optional
            If provided, the lobar parcellation is also saved to this .annot file.

        ctxprefix : str, optional
            Prefix added to the lobe names (e.g. 'ctx-lh-').

        overwrite : bool, optional
            Overwrite out_annot if it already exists. Default is False.

        unknown_color : str, optional
            Hexadecimal color for vertices not assigned to any lobe. Default '#fafafa'.

        inplace : bool, optional
            If True, the current object is modified and returned. If False (default),
            a new AnnotParcellation is returned and the original is left untouched.

        Returns
        -------
        AnnotParcellation
            The lobar parcellation.

        Raises
        ------
        ValueError
            If the grouping does not exist in the JSON file or lobe colors collide.
        FileExistsError
            If out_annot exists and overwrite is False.

        Notes
        -----
        If a region is listed under several lobes, the last lobe in the JSON file
        wins and a warning is issued.

        Examples
        --------
        >>> parc = AnnotParcellation('/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot')
        >>> lobar = parc.group_into_lobes(grouping='desikan')
        >>> lobar.regnames
        ['unknown', 'frontal', 'parietal', 'temporal', 'occipital', 'insula']
        """

        # ── 1. Load and validate the grouping scheme ─────────────────────────────
        lobes_cfg = load_lobes_json(lobes_json)

        if "lobes" not in lobes_cfg:
            if grouping not in lobes_cfg:
                raise ValueError(
                    f"Grouping {grouping!r} not found in the lobes JSON. "
                    f"Available groupings: {list(lobes_cfg.keys())}"
                )
            lobes_cfg = lobes_cfg[grouping]

        lobes = lobes_cfg["lobes"]
        lobe_colors = lobes_cfg.get("colors", {})

        # Fail early on the output file, before doing any work
        if out_annot is not None:
            out_annot = str(out_annot)
            if os.path.exists(out_annot) and not overwrite:
                raise FileExistsError(
                    f"{out_annot} already exists. Use overwrite=True to replace it."
                )

        # ── 2. Resolve colors (generate missing ones) ────────────────────────────
        missing = [lobe for lobe in lobes if lobe not in lobe_colors]
        if missing:
            generated = cltcol.create_distinguishable_colors(len(missing))
            generated = cltcol.harmonize_colors(generated)  # hex strings
            lobe_colors = {**lobe_colors, **dict(zip(missing, generated, strict=False))}

        def _rgb_and_code(hex_color):
            rgb = np.asarray(cltcol.hex2rgb(hex_color), dtype=float).ravel()[:3]
            if rgb.max() <= 1.0:  # hex2rgb returned values in [0, 1]
                rgb = rgb * 255
            rgb = np.round(rgb).astype(int)
            return rgb, int(rgb[0] + rgb[1] * 256 + rgb[2] * 65536)

        bg_rgb, bg_code = _rgb_and_code(unknown_color)

        # ── 3. Build vertex codes and color table, using packed RGB codes ────────
        reg_codes = self.regtable[:, 4]
        new_codes = np.full(self.codes.shape, bg_code, dtype=np.int32)

        table_rows = [[*bg_rgb, 0, bg_code]]
        lobe_names = []
        used_codes = {bg_code}
        region_owner = {}

        for lobe, lobe_regions in lobes.items():
            reg_indexes = cltmisc.get_indexes_by_substring(self.regnames, lobe_regions)
            if len(reg_indexes) == 0:
                continue

            for idx in reg_indexes:
                if idx in region_owner:
                    warnings.warn(
                        f"Region '{self.regnames[idx]}' is assigned to both "
                        f"'{region_owner[idx]}' and '{lobe}'. Keeping '{lobe}'.",
                        stacklevel=2,
                    )
                region_owner[idx] = lobe

            rgb, code = _rgb_and_code(lobe_colors[lobe])
            if code in used_codes:
                raise ValueError(
                    f"The color of lobe '{lobe}' ({lobe_colors[lobe]}) is already used. "
                    "FreeSurfer identifies regions by their packed RGB value, so every "
                    "lobe (and the unknown color) must have a distinct color."
                )
            used_codes.add(code)

            new_codes[np.isin(self.codes, reg_codes[reg_indexes])] = code
            table_rows.append([*rgb, 0, code])
            lobe_names.append(lobe)

        if ctxprefix is not None:
            lobe_names = cltmisc.correct_names(lobe_names, prefix=ctxprefix)

        new_table = np.array(table_rows, dtype=np.int32)
        new_names = ["unknown"] + list(lobe_names)

        # ── 4. Assemble the result ───────────────────────────────────────────────
        # create_from_data drops table rows that no vertex uses (e.g. 'unknown',
        # or a lobe whose regions were all claimed by a later lobe)
        lobar = self if inplace else AnnotParcellation()
        lobar.create_from_data(
            codes=new_codes,
            regtable=new_table,
            regnames=new_names,
            annot_id=f"{self.id}_lobes" if self.id else "lobes",
            hemi=self.hemi,
            filename=out_annot,
        )
        if out_annot is None:
            lobar.filename = lobar.path = lobar.name = None

        # ── 5. Optionally save ───────────────────────────────────────────────────
        if out_annot is not None:
            lobar.save_annotation(out_file=out_annot, overwrite=True)

        return lobar

    ####################################################################################################
    def group_by_names(
        self,
        group_dict: dict,
        keep_ungrouped: bool = True,
        bool_case: bool = False,
    ) -> "AnnotParcellation":
        """
        Group regions by name substrings to create a coarser parcellation.

        Every region whose name contains one of the substrings of a group is merged
        into that group. The vertices are relabeled from the original codes, so the
        groups cannot contaminate each other. It works as
        ``Parcellation.group_by_names``, and the annotation is modified in place.

        Parameters
        ----------
        group_dict : dict
            ``{group_name: {'names': str | list[str], 'color': (R, G, B) | hex str}}``

            - 'names' is required: substring(s) matched against the region names.
            - 'color' is optional. If it is not given, a color distinct from the
              others is generated.

            In an annotation the code of a region is its packed RGB color
            (R + G * 256 + B * 65536), so the 'index' and 'opacity' keys of
            ``Parcellation.group_by_names`` are not used.

        keep_ungrouped : bool, optional
            If True (default), the regions not matched by any group are kept with
            their original name, color and code, after the groups in the color
            table. If False, their vertices become unlabeled (code -1, written as
            unlabeled by ``save_annotation``).

        bool_case : bool, optional
            Case-sensitive substring matching. Default is False.

        Returns
        -------
        AnnotParcellation
            The grouped annotation (the same object).

        Raises
        ------
        ValueError
            If the annotation is not loaded, if group_dict is empty, if a group has
            no 'names' key, if a region matches more than one group, if no group
            matches any region, or if two groups (or a group and an ungrouped
            region) have the same color.

        Notes
        -----
        The names are matched as substrings, so "cuneus" also matches "precuneus".
        A region matched by two groups raises an error, so the substrings must be
        specific enough. A group that matches no region is skipped with a warning.

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot')
        >>> group_dict = {
        ...     'cingulate': {'names': 'cingulate', 'color': '#dc143c'},
        ...     'occipital': {'names': ['lateraloccipital', 'lingual', 'pericalcarine']},
        ... }
        >>> annot.group_by_names(group_dict)
        >>> annot.regnames[:2]
        ['cingulate', 'occipital']
        """

        if not self.is_loaded() or self.regtable is None or self.regnames is None:
            raise ValueError("The annotation is not loaded.")

        if not isinstance(group_dict, dict) or len(group_dict) == 0:
            raise ValueError("group_dict must be a non-empty dictionary.")

        reg_codes = self.regtable[:, 4].astype(int)

        # ── 1. Find the regions of each group ────────────────────────────────────
        groups = []  # (group name, region rows, color as hex or None)
        claimed = {}  # region row -> group name that claimed it
        for group_name, params in group_dict.items():
            if not isinstance(params, dict) or "names" not in params:
                raise ValueError(f"Group '{group_name}' has no 'names' key.")

            filters = cltmisc.to_list(params["names"])
            rows = cltmisc.get_indexes_by_substring(
                input_list=self.regnames,
                or_filter=filters,
                invert=False,
                bool_case=bool_case,
            )

            if len(rows) == 0:
                warnings.warn(
                    f"Group '{group_name}' ({filters}) matched no region and is skipped.",
                    stacklevel=2,
                )
                continue

            # A region matched by two groups is ambiguous
            for row in rows:
                if row in claimed:
                    raise ValueError(
                        f"Region '{self.regnames[row]}' matches both "
                        f"'{claimed[row]}' and '{group_name}'. Use more specific substrings."
                    )
                claimed[row] = group_name

            color = params.get("color")
            if color is not None:
                color = cltcol.harmonize_colors([color], output_format="hex")[0]
            groups.append((str(group_name), list(rows), color))

        if len(groups) == 0:
            raise ValueError("None of the groups matched any region in the annotation.")

        if keep_ungrouped:
            ungrouped_rows = [i for i in range(len(self.regnames)) if i not in claimed]
        else:
            ungrouped_rows = []

        # ── 2. Resolve the colors and their packed codes ─────────────────────────
        def _rgb_and_code(hex_color):
            rgb = cltcol.harmonize_colors([hex_color], output_format="rgb")[0]
            rgb = np.asarray(rgb, dtype=int)
            return rgb, int(rgb[0] + rgb[1] * 256 + rgb[2] * 65536)

        # Codes taken by the ungrouped regions that are kept
        used_codes = {int(reg_codes[i]): self.regnames[i] for i in ungrouped_rows}

        group_rgbs = [None] * len(groups)
        group_codes = [None] * len(groups)
        for k, (group_name, _, color) in enumerate(groups):
            if color is None:
                continue
            rgb, code = _rgb_and_code(color)
            if code in used_codes:
                raise ValueError(
                    f"The color of group '{group_name}' ({color}) is already used by "
                    f"'{used_codes[code]}'. FreeSurfer identifies regions by their packed "
                    "RGB value, so every region must have a distinct color."
                )
            used_codes[code] = group_name
            group_rgbs[k], group_codes[k] = rgb, code

        # Generate the missing colors, avoiding the ones already taken
        missing = [k for k in range(len(groups)) if group_codes[k] is None]
        if missing:
            taken = [
                cltcol.harmonize_colors(
                    [[c % 256, (c // 256) % 256, (c // 65536) % 256]],
                    output_format="hex",
                )[0]
                for c in used_codes
            ]
            candidates = cltcol.create_distinguishable_colors(
                len(missing) + len(taken),
                output_format="hex",
                exclude_colors=taken or None,
            )
            for k in missing:
                for color in candidates:
                    rgb, code = _rgb_and_code(color)
                    if code not in used_codes:
                        break
                else:
                    raise ValueError("Could not generate a distinct color for a group.")
                used_codes[code] = groups[k][0]
                group_rgbs[k], group_codes[k] = rgb, code

        # ── 3. Relabel the vertices from the original codes ──────────────────────
        orig_codes = self.codes
        if keep_ungrouped:
            new_codes = np.array(orig_codes, dtype=np.int32, copy=True)
        else:
            new_codes = np.full(np.shape(orig_codes), -1, dtype=np.int32)

        table_rows = []
        new_names = []
        for k, (group_name, rows, _) in enumerate(groups):
            new_codes[np.isin(orig_codes, reg_codes[rows])] = group_codes[k]
            table_rows.append([*group_rgbs[k], 0, group_codes[k]])
            new_names.append(group_name)

        for i in ungrouped_rows:
            table_rows.append(self.regtable[i, :].astype(int).tolist())
            new_names.append(self.regnames[i])

        # ── 4. Update the annotation ─────────────────────────────────────────────
        self.codes = new_codes
        self.regtable = np.array(table_rows, dtype=np.int32)
        self.regnames = new_names

        return self

    ####################################################################################################
    def replace_color(
        self,
        region_name: str,
        color: str | list | tuple | np.ndarray,
    ) -> "AnnotParcellation":
        """
        Replace the color of a region.

        In an annotation the code of a region is its packed RGB color
        (R + G * 256 + B * 65536). The new color is written in the color table of the
        region, its code (fifth column of ``regtable``) is computed from it, and the
        vertices of the region are relabeled with the new code. The annotation is
        modified in place.

        Parameters
        ----------
        region_name : str
            Name of the region, as it appears in ``regnames`` (exact match).

        color : str, list, tuple or np.ndarray
            New color, as a hex string (e.g. "#ff0000") or RGB values (0-255, or
            0-1 floats).

        Returns
        -------
        AnnotParcellation
            The annotation with the new color (the same object).

        Raises
        ------
        ValueError
            If the annotation is not loaded, if the region is not in the annotation,
            if another region already has the new color (two regions cannot share a
            code), or if some vertices outside the color table already have the code
            of the new color.

        TypeError
            If region_name is not a string.

        Examples
        --------
        >>> annot = AnnotParcellation('/opt/freesurfer/subjects/fsaverage/label/lh.aparc.annot')
        >>> annot.replace_color('precentral', '#ff0000')
        >>> annot.get_info_from_name('precentral')['precentral']['id']  # 255 + 0 * 256 + 0 * 65536
        255
        """

        if not self.is_loaded() or self.regtable is None or self.regnames is None:
            raise ValueError("The annotation is not loaded.")

        if not isinstance(region_name, str):
            raise TypeError(
                f"region_name must be a str, got {type(region_name).__name__!r}."
            )

        if region_name not in self.regnames:
            raise ValueError(f"Region '{region_name}' not found in the annotation.")

        # Position of the region, and its current code
        idx = self.regnames.index(region_name)
        old_code = int(self.regtable[idx, 4])

        # New color and its packed RGB code
        rgb = np.asarray(
            cltcol.harmonize_colors([color], output_format="rgb")[0], dtype=int
        )
        new_code = int(rgb[0] + rgb[1] * 256 + rgb[2] * 65536)

        if new_code == old_code:
            return self

        # Two regions with the same code cannot be told apart
        others = np.delete(self.regtable[:, 4].astype(int), idx)
        if new_code in others:
            other = self.regnames[int(np.where(self.regtable[:, 4] == new_code)[0][0])]
            raise ValueError(
                f"The color {cltcol.harmonize_colors([rgb])[0]} is already used by "
                f"'{other}'. FreeSurfer identifies regions by their packed RGB value, "
                "so every region must have a distinct color."
            )

        # Vertices with a code that is not in the table (e.g. 0 on the medial wall)
        # would join the region if they had the new code
        codes = np.array(self.codes, copy=True)
        if np.any(codes == new_code):
            raise ValueError(
                f"The color {cltcol.harmonize_colors([rgb])[0]} gives the code "
                f"{new_code}, which some vertices outside the color table already "
                "have. Choose another color."
            )

        # Relabel the vertices of the region. The arrays are copied, so arrays
        # shared with other objects are not changed
        codes[codes == old_code] = new_code
        regtable = np.array(self.regtable, copy=True)
        regtable[idx, :3] = rgb
        regtable[idx, 4] = new_code

        self.codes = codes
        self.regtable = regtable

        return self


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############          Section 2: Class to work with FreeSurfer subjects                 ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
class FreeSurferSubject:
    """
    A comprehensive class for managing and analyzing FreeSurfer subject data.

    This class provides methods to work with FreeSurfer subjects, including
    initialization of file structures, processing status checking, launching
    FreeSurfer commands, and extracting morphometric statistics.
    """

    ####################################################################################################
    def __init__(self, subj_id: str, subjs_dir: str | Path = None):
        """
        Initialize the FreeSurferSubject object with subject ID and subjects directory.

        Creates organized dictionaries containing paths to all standard FreeSurfer
        outputs including MRI volumes, surface files, parcellations, and statistics.

        Parameters
        ----------
        subj_id : str
            FreeSurfer subject identifier matching the directory name in the
            FreeSurfer subjects directory.

        subjs_dir : str or Path, optional
            Path to the FreeSurfer subjects directory. If None, uses the
            SUBJECTS_DIR environment variable. Directory will be created
            if it doesn't exist. Default is None.

        Attributes
        ----------
        subj_id : str
            The subject identifier.

        subjs_dir : str
            Path to the FreeSurfer subjects directory.

        fs_files : dict
            Nested dictionary containing organized paths to all FreeSurfer files
            organized by data type (mri, surf, stats) and hemisphere.

        Examples
        --------
        >>> subject = FreeSurferSubject('sub-001')
        >>> print(subject.fs_files['mri']['T1'])
        >>> lh_thickness = subject.fs_files['surf']['lh']['map']['thickness']
        """

        if subjs_dir is None:
            self.subjs_dir = os.environ.get("SUBJECTS_DIR")
            if not self.subjs_dir:
                raise ValueError(
                    "The subjects directory must be passed as subjs_dir or set in "
                    "the SUBJECTS_DIR environment variable."
                )
        else:
            if isinstance(subjs_dir, Path):
                subjs_dir = str(subjs_dir)

            if not os.path.exists(subjs_dir):
                # Create the folder
                os.makedirs(subjs_dir, exist_ok=True)

                print(
                    f"Warning: Directory {subjs_dir} does not exist. It will be created."
                )

            self.subjs_dir = subjs_dir

        self.subj_id = subj_id

        # Generate a dictionary of the FreeSurfer files
        self._index_files()

    ####################################################################################################
    def _index_files(self):
        """
        Look for the FreeSurfer files of the subject and organize their paths.

        Sets ``fs_files`` (paths of the files that exist, empty strings for the
        ones that do not) and ``fs_files_count`` (number of files found by type).
        It is called when the object is created and every time the processing
        status is checked, so files created later are taken into account.
        """

        subj_dir = os.path.join(self.subjs_dir, self.subj_id)

        self.fs_files = {}
        mri_dict = {}
        count_mri = 0
        mri_dict["orig"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "orig.mgz")
        )
        if mri_dict["orig"] != "":
            count_mri += 1

        mri_dict["brainmask"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "brainmask.mgz")
        )
        if mri_dict["brainmask"] != "":
            count_mri += 1

        mri_dict["T1"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "T1.mgz")
        )
        if mri_dict["T1"] != "":
            count_mri += 1

        mri_dict["talairach"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "transforms", "talairach.lta")
        )
        if mri_dict["talairach"] != "":
            count_mri += 1

        vol_parc_dict = {}
        count_vparc = 0
        vol_parc_dict["aseg"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "aseg.mgz")
        )
        if vol_parc_dict["aseg"] != "":
            count_vparc += 1

        vol_parc_dict["desikan+aseg"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "aparc+aseg.mgz")
        )
        if vol_parc_dict["desikan+aseg"] != "":
            count_vparc += 1

        vol_parc_dict["destrieux+aseg"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "aparc.a2009s+aseg.mgz")
        )
        if vol_parc_dict["destrieux+aseg"] != "":
            count_vparc += 1

        vol_parc_dict["dkt+aseg"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "aparc.DKTatlas+aseg.mgz")
        )
        if vol_parc_dict["dkt+aseg"] != "":
            count_vparc += 1

        vol_parc_dict["ribbon"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "ribbon.mgz")
        )
        if vol_parc_dict["ribbon"] != "":
            count_vparc += 1

        vol_parc_dict["wm"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "wm.mgz")
        )
        if vol_parc_dict["wm"] != "":
            count_vparc += 1

        vol_parc_dict["wmparc"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "mri", "wmparc.mgz")
        )
        if vol_parc_dict["wmparc"] != "":
            count_vparc += 1

        self.fs_files["mri"] = mri_dict
        self.fs_files["mri"]["parc"] = vol_parc_dict

        # Creating the Surf dictionary
        surf_dict = {}
        (
            lh_s_dict,
            lh_m_dict,
            lh_p_dict,
            lh_t_dict,
            lh_s_count,
            lh_m_count,
            lh_p_count,
            lh_t_count,
        ) = self.get_hemi_dicts(subj_dir=subj_dir, hemi="lh")

        (
            rh_s_dict,
            rh_m_dict,
            rh_p_dict,
            rh_t_dict,
            rh_s_count,
            rh_m_count,
            rh_p_count,
            rh_t_count,
        ) = self.get_hemi_dicts(subj_dir=subj_dir, hemi="rh")

        surf_dict["lh"] = {}
        surf_dict["lh"]["mesh"] = lh_s_dict
        surf_dict["lh"]["map"] = lh_m_dict
        surf_dict["lh"]["parc"] = lh_p_dict

        surf_dict["rh"] = {}
        surf_dict["rh"]["mesh"] = rh_s_dict
        surf_dict["rh"]["map"] = rh_m_dict
        surf_dict["rh"]["parc"] = rh_p_dict

        self.fs_files["surf"] = surf_dict

        # Creating the Stats dictionary
        stats_dict = {}
        global_dict = {}
        count_stats = 0
        global_dict["aseg"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "stats", "aseg.stats")
        )
        if global_dict["aseg"] != "":
            count_stats += 1

        global_dict["wmparc"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "stats", "wmparc.stats")
        )
        if global_dict["wmparc"] != "":
            count_stats += 1

        global_dict["brainvol"] = cltmisc_utils.exist_file(
            os.path.join(subj_dir, "stats", "brainvol.stats")
        )
        if global_dict["brainvol"] != "":
            count_stats += 1

        stats_dict["global"] = global_dict
        stats_dict["lh"] = lh_t_dict
        stats_dict["rh"] = rh_t_dict

        self.fs_files["stats"] = stats_dict
        self.fs_files_count = {
            "mri": count_mri,
            "vparc": count_vparc,
            "surf": lh_s_count + rh_s_count,
            "map": lh_m_count + rh_m_count,
            "sparc": lh_p_count + rh_p_count,
            "stats": count_stats + lh_t_count + rh_t_count,
        }

    ####################################################################################################
    def get_hemi_dicts(self, subj_dir: str, hemi: str):
        """
        Create organized dictionaries containing hemisphere-specific FreeSurfer file paths.

        Helper method that constructs structured dictionaries for surface meshes,
        morphometric maps, parcellations, and statistics files for a specified hemisphere.

        Parameters
        ----------
        subj_dir : str
            Path to the FreeSurfer subject directory.

        hemi : str
            Hemisphere identifier ('lh' or 'rh').

        Returns
        -------
        s_dict : dict
            Surface mesh file paths (pial, white, inflated, sphere, mid). Empty string if not found.
            The mid surface is not a recon-all output; see :meth:`create_mid_surface`.

        m_dict : dict
            Morphometric map file paths (curv, sulc, thickness, area, volume, lgi). Empty string if not found.

        p_dict : dict
            Parcellation annotation file paths (desikan, destrieux, dkt). Empty string if not found.

        t_dict : dict
            Statistics file paths for each parcellation and curvature. Empty string if not found.

        Examples
        --------
        >>> surf, maps, parc, stats = subject.get_hemi_dicts(subj_dir, 'lh')
        >>> print(surf['pial'])
        """

        surf_dir = os.path.join(subj_dir, "surf")
        label_dir = os.path.join(subj_dir, "label")
        stats_dir = os.path.join(subj_dir, "stats")
        s_count = 0
        m_count = 0
        p_count = 0
        t_count = 0

        # Surface dictionary
        s_dict = {
            "pial": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.pial")),
            "white": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.white")),
            "inflated": cltmisc_utils.exist_file(
                os.path.join(surf_dir, f"{hemi}.inflated")
            ),
            "sphere": cltmisc_utils.exist_file(
                os.path.join(surf_dir, f"{hemi}.sphere")
            ),
            # Not produced by recon-all; created by create_mid_surface
            "mid": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.mid")),
        }
        s_count += sum([1 for key in s_dict.keys() if s_dict[key] != ""])

        # Morphometric map dictionary
        m_dict = {
            "curv": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.curv")),
            "sulc": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.sulc")),
            "thickness": cltmisc_utils.exist_file(
                os.path.join(surf_dir, f"{hemi}.thickness")
            ),
            "area": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.area")),
            "volume": cltmisc_utils.exist_file(
                os.path.join(surf_dir, f"{hemi}.volume")
            ),
            "lgi": cltmisc_utils.exist_file(os.path.join(surf_dir, f"{hemi}.pial_lgi")),
        }
        m_count += sum([1 for key in m_dict.keys() if m_dict[key] != ""])

        # Parcellation dictionary
        p_dict = {
            "desikan": cltmisc_utils.exist_file(
                os.path.join(label_dir, f"{hemi}.aparc.annot")
            ),
            "destrieux": cltmisc_utils.exist_file(
                os.path.join(label_dir, f"{hemi}.aparc.a2009s.annot")
            ),
            "dkt": cltmisc_utils.exist_file(
                os.path.join(label_dir, f"{hemi}.aparc.DKTatlas.annot")
            ),
        }
        p_count += sum([1 for key in p_dict.keys() if p_dict[key] != ""])

        # Statistics dictionary
        t_dict = {
            "desikan": cltmisc_utils.exist_file(
                os.path.join(stats_dir, f"{hemi}.aparc.stats")
            ),
            "destrieux": cltmisc_utils.exist_file(
                os.path.join(stats_dir, f"{hemi}.aparc.a2009s.stats")
            ),
            "dkt": cltmisc_utils.exist_file(
                os.path.join(stats_dir, f"{hemi}.aparc.DKTatlas.stats")
            ),
            "curv": cltmisc_utils.exist_file(
                os.path.join(stats_dir, f"{hemi}.curv.stats")
            ),
        }
        t_count += sum([1 for key in t_dict.keys() if t_dict[key] != ""])

        return s_dict, m_dict, p_dict, t_dict, s_count, m_count, p_count, t_count

    ####################################################################################################
    def get_proc_status(self):
        """
        Check the FreeSurfer processing status for this subject.

        Evaluates which FreeSurfer processing stages have been completed by
        checking for the existence of key output files. The files are looked
        for again each time, so the status reflects the current state of the
        subject folder. Handles missing pial surface files by copying from
        pial.T1 files when needed.

        Attributes Set
        --------------
        pstatus : str
            Processing status: 'unprocessed', 'autorecon1', 'autorecon2', or 'processed'.

        Notes
        -----
        - 'unprocessed': No processing done
        - 'autorecon1': Basic preprocessing completed
        - 'autorecon2': Surface reconstruction completed
        - 'processed': Full processing including parcellation completed

        Examples
        --------
        >>> subject.get_proc_status()
        >>> print(f"Status: {subject.pstatus}")
        >>> if subject.pstatus == 'processed':
        ...     print("Ready for analysis")
        """

        # Check if the FreeSurfer subject id exists
        if not os.path.isdir(os.path.join(self.subjs_dir, self.subj_id)):
            pstatus = "unprocessed"
        else:

            # Check if the pial files exist because this file is missing in some FreeSurfer versions
            lh_pial = os.path.join(self.subjs_dir, self.subj_id, "surf", "lh.pial")
            lh_pial_t1 = os.path.join(
                self.subjs_dir, self.subj_id, "surf", "lh.pial.T1"
            )
            rh_pial = os.path.join(self.subjs_dir, self.subj_id, "surf", "rh.pial")
            rh_pial_t1 = os.path.join(
                self.subjs_dir, self.subj_id, "surf", "rh.pial.T1"
            )

            if os.path.isfile(lh_pial_t1) and not os.path.isfile(lh_pial):
                # Copy the lh.pial.T1 to lh.pial
                shutil.copy(lh_pial_t1, lh_pial)

            if os.path.isfile(rh_pial_t1) and not os.path.isfile(rh_pial):
                # Copy the rh.pial.T1 to rh.pial
                shutil.copy(rh_pial_t1, rh_pial)

            # Look for the files again: the subject may have changed since the object
            # was created, and the pial surfaces may have just been restored
            self._index_files()

            # Check the FreeSurfer files
            arecon1_files = [
                self.fs_files["mri"]["T1"],
                self.fs_files["mri"]["brainmask"],
                self.fs_files["mri"]["orig"],
            ]

            arecon2_files = [
                self.fs_files["mri"]["talairach"],
                self.fs_files["mri"]["parc"]["wm"],
                self.fs_files["surf"]["lh"]["mesh"]["pial"],
                self.fs_files["surf"]["rh"]["mesh"]["pial"],
                self.fs_files["surf"]["lh"]["mesh"]["white"],
                self.fs_files["surf"]["rh"]["mesh"]["white"],
                self.fs_files["surf"]["lh"]["mesh"]["inflated"],
                self.fs_files["surf"]["rh"]["mesh"]["inflated"],
                self.fs_files["surf"]["lh"]["map"]["curv"],
                self.fs_files["surf"]["rh"]["map"]["curv"],
                self.fs_files["surf"]["lh"]["map"]["sulc"],
                self.fs_files["surf"]["rh"]["map"]["sulc"],
                self.fs_files["stats"]["lh"]["curv"],
                self.fs_files["stats"]["rh"]["curv"],
            ]

            arecon3_files = [
                self.fs_files["mri"]["parc"]["aseg"],
                self.fs_files["mri"]["parc"]["desikan+aseg"],
                self.fs_files["mri"]["parc"]["destrieux+aseg"],
                self.fs_files["mri"]["parc"]["dkt+aseg"],
                self.fs_files["mri"]["parc"]["wmparc"],
                self.fs_files["mri"]["parc"]["ribbon"],
                self.fs_files["surf"]["lh"]["mesh"]["sphere"],
                self.fs_files["surf"]["rh"]["mesh"]["sphere"],
                self.fs_files["surf"]["lh"]["map"]["thickness"],
                self.fs_files["surf"]["rh"]["map"]["thickness"],
                self.fs_files["surf"]["lh"]["map"]["area"],
                self.fs_files["surf"]["rh"]["map"]["area"],
                self.fs_files["surf"]["lh"]["map"]["volume"],
                self.fs_files["surf"]["rh"]["map"]["volume"],
                self.fs_files["surf"]["lh"]["parc"]["desikan"],
                self.fs_files["surf"]["rh"]["parc"]["desikan"],
                self.fs_files["surf"]["lh"]["parc"]["destrieux"],
                self.fs_files["surf"]["rh"]["parc"]["destrieux"],
                self.fs_files["surf"]["lh"]["parc"]["dkt"],
                self.fs_files["surf"]["rh"]["parc"]["dkt"],
                self.fs_files["stats"]["lh"]["desikan"],
                self.fs_files["stats"]["rh"]["desikan"],
                self.fs_files["stats"]["lh"]["destrieux"],
                self.fs_files["stats"]["rh"]["destrieux"],
                self.fs_files["stats"]["lh"]["dkt"],
                self.fs_files["stats"]["rh"]["dkt"],
            ]

            # Check if the files exist in the FreeSurfer subject directory for auto-recon1
            if all(os.path.exists(f) for f in arecon1_files):
                arecon1_bool = True
            else:
                arecon1_bool = False

            # Check if the files exist in the FreeSurfer subject directory for auto-recon2
            if all(os.path.exists(f) for f in arecon2_files):
                arecon2_bool = True
            else:
                arecon2_bool = False

            # Check if the files exist in the FreeSurfer subject directory for auto-recon3
            if all(os.path.exists(f) for f in arecon3_files):
                arecon3_bool = True
            else:
                arecon3_bool = False

            # Check the processing status
            if arecon3_bool and arecon2_bool and arecon1_bool:
                pstatus = "processed"
            elif arecon2_bool and arecon1_bool and not arecon3_bool:
                pstatus = "autorecon2"
            elif arecon1_bool and not arecon2_bool and not arecon3_bool:
                pstatus = "autorecon1"
            else:
                pstatus = "unprocessed"

        self.pstatus = pstatus

    ##################################################################################################
    def get_cras(self) -> tuple:
        """
        Extract the CRAS (Center of Rotation in AC-PC Space) coordinates from the Talairach transform file.
        Reads the Talairach transform file (talairach.lta) to extract the CRAS coordinates,
        which represent the center of rotation in the AC-PC aligned space. These coordinates
        are essential for accurate spatial normalization and alignment of brain images.

        Parameters
        ----------
        None

        Returns
        -------
        cras : tuple
            A tuple containing the CRAS coordinates (x, y, z) in millimeters. They
            are also stored in the ``cras`` attribute.

        Raises
        ------
        ValueError
            If the Talairach transform file does not exist.

        Examples
        --------
        >>> subject.get_cras()
        >>> print(f"CRAS coordinates: {subject.cras}")
        """

        self._index_files()
        lta_file = self.fs_files["mri"]["talairach"]

        if not os.path.isfile(lta_file):
            raise ValueError(
                "The Talairach transform file does not exist. Please run at least autorecon2"
            )

        self.cras = get_cras_coordinates(lta_file)
        return self.cras

    ####################################################################################################
    def launch_freesurfer(
        self,
        t1w_img: str | Path = None,
        proc_stage: str | list = "all",
        extra_proc: str | list = None,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        fs_license: str | Path = None,
        overwrite=False,
    ):
        """
        Launch FreeSurfer recon-all processing with flexible options and containerization support.

        Provides interface for running FreeSurfer's recon-all pipeline with support
        for containerized execution, incremental processing, and additional modules.

        Parameters
        ----------
        t1w_img : str or Path, optional
            Path to input T1-weighted MRI image. Required for unprocessed subjects.

        proc_stage : str or list, optional
            Processing stage(s): 'all', 'autorecon1', 'autorecon2', 'autorecon3',
            or list of stages. Default is 'all'.

        extra_proc : str or list, optional
            Additional modules: 'lgi', 'thalamus', 'brainstem', 'hippocampus',
            'amygdala', 'hypothalamus'. Default is None.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization.

        fs_license : str or Path, optional
            Path to FreeSurfer license file for containers.

        overwrite : bool, optional
            overwrite reprocessing even if outputs exist. Default is False.

        Returns
        -------
        proc_status : str
            Updated processing status after completion.

        Raises
        ------
        ValueError
            If invalid processing stages or missing required files.

        Examples
        --------
        >>> # Basic processing
        >>> status = subject.launch_freesurfer(t1w_img='/data/T1w.nii.gz')
        >>>
        >>> # With extra modules
        >>> status = subject.launch_freesurfer(
        ...     t1w_img='/data/T1w.nii.gz',
        ...     extra_proc=['lgi', 'hippocampus']
        ... )
        >>>
        >>> # Using Docker
        >>> status = subject.launch_freesurfer(
        ...     t1w_img='/data/T1w.nii.gz',
        ...     cont_tech='docker',
        ...     cont_image='freesurfer/freesurfer:7.2.0'
        ... )
        """

        # Check the processing stages before doing anything
        val_stages = ["all", "autorecon1", "autorecon2", "autorecon3"]

        if isinstance(proc_stage, str):
            proc_stage = [proc_stage]

        proc_stage = [stage.lower() for stage in proc_stage]

        for stage in proc_stage:
            if stage not in val_stages:
                raise ValueError(f"Stage {stage} is not valid")

        if "all" in proc_stage:
            proc_stage = ["all"]

        # Check the extra processing stages
        val_extra_stages = [
            "lgi",
            "thalamus",
            "brainstem",
            "hippocampus",
            "amygdala",
            "hypothalamus",
        ]
        if extra_proc is not None:
            if isinstance(extra_proc, str):
                extra_proc = [extra_proc]

            # Put the extra processing stages in lower case
            extra_proc = [stage.lower() for stage in extra_proc]

            # If hippocampus and amygdala are in the list, remove amygdala from the list
            if "hippocampus" in extra_proc and "amygdala" in extra_proc:
                extra_proc.remove("amygdala")

            for stage in extra_proc:
                if stage not in val_extra_stages:
                    raise ValueError(f"Stage {stage} is not valid")

        if t1w_img is not None:
            t1w_img = str(t1w_img)
            if not os.path.isfile(t1w_img):
                raise ValueError("The T1w image does not exist")

        # Set the FreeSurfer directory (recon-all reads it from the environment)
        FreeSurferSubject.set_freesurfer_directory(self.subjs_dir)
        self.subjs_dir = str(self.subjs_dir)

        # For containerization
        mount_dirs = []
        if cont_tech == "singularity" or cont_tech == "docker":

            # Detecting the Subjects directorycontainer
            cmd_bashargs = ["echo", "$SUBJECTS_DIR"]
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command
            out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
            cont_subjs_dir = out_cmd.stdout.split("\n")[0]
            if cont_tech == "singularity":
                mount_dirs.append("--bind")
            elif cont_tech == "docker":
                mount_dirs.append("-v")
            mount_dirs.append(self.subjs_dir + ":" + cont_subjs_dir)

            # Detecting the Subjects directorycontainer
            cmd_bashargs = ["echo", "$FREESURFER_HOME"]
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command
            out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
            cont_license = os.path.join(out_cmd.stdout.split("\n")[0], "license.txt")
            if fs_license is not None:
                if isinstance(fs_license, Path):
                    fs_license = str(fs_license)

                if cont_tech == "singularity":
                    mount_dirs.append("--bind")
                elif cont_tech == "docker":
                    mount_dirs.append("-v")
                mount_dirs.append(fs_license + ":" + cont_license)

        # The FreeSurfer scripts of the versions before 7.3.0 are different. When the
        # version cannot be determined, the recent commands are used
        ver_tuple = _version_tuple(
            get_version(cont_tech=cont_tech, cont_image=cont_image)
        )
        legacy_scripts = ver_tuple is not None and ver_tuple < (7, 3, 0)

        def run(cmd_bashargs, env=None):
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command
            subprocess.run(
                cmd_cont,
                stderr=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )  # Running container command

        # The status is always checked again, as the subject may have changed
        self.get_proc_status()
        proc_status = self.pstatus
        subj_path = os.path.join(self.subjs_dir, self.subj_id)
        has_orig = os.path.isfile(os.path.join(subj_path, "mri", "orig.mgz"))

        def first_stage_command(stage):
            """recon-all command that imports the image (or uses the existing orig.mgz)."""
            if t1w_img is not None:
                return [
                    "recon-all",
                    "-i",
                    t1w_img,
                    "-subjid",
                    self.subj_id,
                    "-" + stage,
                ]
            if has_orig:
                return ["recon-all", "-subjid", self.subj_id, "-" + stage]
            raise ValueError(
                "t1w_img is required to process a subject without an orig.mgz volume"
            )

        if overwrite:
            # Run the requested stages again, whatever the status of the subject
            if t1w_img is None:
                if has_orig:
                    for st in proc_stage:
                        run(["recon-all", "-subjid", self.subj_id, "-" + st])
            else:
                for st in proc_stage:
                    run(
                        [
                            "recon-all",
                            "-subjid",
                            self.subj_id,
                            "-i",
                            t1w_img,
                            "-" + st,
                        ]
                    )

        elif proc_stage == ["all"]:
            # Run what is missing
            if proc_status == "unprocessed":
                run(first_stage_command("all"))
            elif proc_status == "autorecon1":
                run(["recon-all", "-subjid", self.subj_id, "-autorecon2"])
                run(["recon-all", "-subjid", self.subj_id, "-autorecon3"])
            elif proc_status == "autorecon2":
                run(["recon-all", "-subjid", self.subj_id, "-autorecon3"])

        else:
            # Run only the requested stages that the subject has not completed
            done = {"unprocessed": 0, "autorecon1": 1, "autorecon2": 2, "processed": 3}[
                proc_status
            ]
            for st in proc_stage:
                if done >= int(st[-1]):
                    continue
                if st == "autorecon1":
                    run(first_stage_command(st))
                else:
                    run(["recon-all", "-subjid", self.subj_id, "-" + st])

        self.get_proc_status()
        proc_status = self.pstatus

        # Processing extra stages
        if extra_proc is not None:
            if isinstance(extra_proc, str):
                extra_proc = [extra_proc]

            cmd_list = []
            for stage in extra_proc:
                if stage in val_extra_stages:
                    if stage == "lgi":  # Compute the local gyrification index

                        if (
                            not os.path.isfile(
                                self.fs_files["surf"]["lh"]["map"]["lgi"]
                            )
                            and not os.path.isfile(
                                self.fs_files["surf"]["rh"]["map"]["lgi"]
                            )
                        ) or overwrite:
                            cmd_bashargs = [
                                "recon-all",
                                "-subjid",
                                self.subj_id,
                                "-lgi",
                            ]
                            cmd_list.append(cmd_bashargs)

                    elif (
                        stage == "thalamus"
                    ):  # Segment the thalamic nuclei using the thalamic nuclei segmentation tool

                        th_files = glob(
                            os.path.join(
                                self.subjs_dir, self.subj_id, "mri", "ThalamicNuclei.*"
                            )
                        )

                        if len(th_files) != 3 or overwrite:
                            if legacy_scripts:
                                cmd_bashargs = [
                                    "segmentThalamicNuclei.sh",
                                    self.subj_id,
                                    self.subjs_dir,
                                ]
                            else:
                                cmd_bashargs = [
                                    "segment_subregions",
                                    "thalamus",
                                    "--cross",
                                    self.subj_id,
                                ]

                            cmd_list.append(cmd_bashargs)

                    elif stage == "brainstem":  # Segment the brainstem structures

                        bs_files = glob(
                            os.path.join(
                                self.subjs_dir, self.subj_id, "mri", "brainstemS*"
                            )
                        )

                        if len(bs_files) != 3 or overwrite:
                            if legacy_scripts:
                                cmd_bashargs = [
                                    "segmentBS.sh",
                                    self.subj_id,
                                    self.subjs_dir,
                                ]
                            else:
                                cmd_bashargs = [
                                    "segment_subregions",
                                    "brainstem",
                                    "--cross",
                                    self.subj_id,
                                ]

                            cmd_list.append(cmd_bashargs)

                    elif (
                        stage == "hippocampus" or stage == "amygdala"
                    ):  # Segment the hippocampal subfields

                        ha_files = glob(
                            os.path.join(
                                self.subjs_dir,
                                self.subj_id,
                                "mri",
                                "*hippoAmygLabels.*",
                            )
                        )

                        if len(ha_files) != 16 or overwrite:
                            if (
                                legacy_scripts
                            ):  # Use the FreeSurfer script for versions below 7.3.0
                                cmd_bashargs = [
                                    "segmentHA_T1.sh",
                                    self.subj_id,
                                    self.subjs_dir,
                                ]
                            else:
                                cmd_bashargs = [
                                    "segment_subregions",
                                    "hippo-amygdala",
                                    "--cross",
                                    self.subj_id,
                                ]

                            cmd_list.append(cmd_bashargs)

                    elif stage == "hypothalamus":  # Segment the hypothalamic subunits

                        hy_files = glob(
                            os.path.join(
                                self.subjs_dir,
                                self.subj_id,
                                "mri",
                                "hypothalamic_subunits*",
                            )
                        )
                        if len(hy_files) != 3 or overwrite:
                            cmd_bashargs = [
                                "mri_segment_hypothalamic_subunits",
                                "--s",
                                self.subj_id,
                                "--sd",
                                self.subjs_dir,
                                "--write_posteriors",
                            ]
                            cmd_list.append(cmd_bashargs)

            if len(cmd_list) > 0:

                # The segmentation scripts write the posterior probabilities when
                # WRITE_POSTERIORS is set
                seg_env = {**os.environ, "WRITE_POSTERIORS": "1"}
                for cmd_bashargs in cmd_list:
                    cmd_cont = cltmisc.generate_container_command(
                        cmd_bashargs, cont_tech, cont_image
                    )
                    cmd_cont = cmd_cont[:2] + mount_dirs + cmd_cont[2:]

                    subprocess.run(
                        cmd_cont,
                        stderr=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        text=True,
                        env=seg_env,
                    )  # Running container command

        return proc_status

    ####################################################################################################
    def create_stats_table(
        self,
        lobes_grouping: str = "desikan",
        add_bids_entities: bool = False,
        output_file: str | Path = None,
    ) -> pd.DataFrame:
        """
        Generate comprehensive FreeSurfer statistics table combining morphometric measurements.

        Extracts and organizes cortical and volumetric measurements from FreeSurfer
        outputs into a structured DataFrame suitable for analysis.

        Parameters
        ----------
        lobes_grouping : str, optional
            Parcellation grouping method for lobar regions: 'desikan' or
            'desikan+cingulate'. Default is 'desikan'.

        add_bids_entities : bool, optional
            Whether to extract BIDS entities from subject ID. Default is False.

        output_file : str or Path, optional
            Path to save the DataFrame as CSV. If None, not saved. Default is None.

        Returns
        -------
        pd.DataFrame
            Comprehensive statistics table with surface-based and volumetric
            measurements across multiple parcellation schemes.

        Attributes Set
        --------------
        stats_table : pd.DataFrame
            The generated statistics table stored as object attribute.

        Examples
        --------
        >>> # Generate basic stats table
        >>> stats_df = subject.create_stats_table()
        >>> print(f"Generated {len(stats_df)} measurements")
        >>>
        >>> # Save to file with BIDS entities
        >>> stats_df = subject.create_stats_table(
        ...     add_bids_entities=True,
        ...     output_file='/results/subject_stats.csv'
        ... )
        """

        from . import morphometrytools as morpho

        # Compute morphometric statistics
        lh_surf_df = self.surface_hemi_morpho(hemi="lh", lobes_grouping=lobes_grouping)
        rh_surf_df = self.surface_hemi_morpho(hemi="rh", lobes_grouping=lobes_grouping)
        vol_df = self.volume_morpho()

        # Adding the volumes extracted by FreeSurfer and stored at aseg.stats
        stats_df, _ = morpho.parse_freesurfer_stats_fromaseg(
            self.fs_files["stats"]["global"]["aseg"], add_bids_entities=False
        )
        stats_df.insert(4, "Atlas", "")

        # Parsing global metrics from aseg.mgz
        global_df, _ = morpho.parse_freesurfer_global_fromaseg(
            self.fs_files["stats"]["global"]["aseg"], add_bids_entities=False
        )
        global_df.insert(4, "Atlas", "")

        # Combine all data into a single DataFrame
        stats_table = pd.concat(
            [global_df, stats_df, vol_df, lh_surf_df, rh_surf_df], axis=0
        )

        # Adding the entities related to BIDs
        if add_bids_entities:
            ent_list = cltbids.entities4table(selected_entities=self.subj_id)

            df_add = cltbids.entities_to_table(
                filepath=self.subj_id, entities_to_extract=ent_list
            )

            stats_table = cltmisc.expand_and_concatenate(df_add, stats_table)
        else:
            # Expand a first dataframe and concatenate with the second dataframe
            stats_table.insert(0, "Participant", self.subj_id)

        # Adding the table as an attribute
        self.stats_table = stats_table

        # Save the DataFrame to a file if an output path is specified
        if output_file:
            if isinstance(output_file, Path):
                output_file = str(output_file)

            stats_table.to_csv(output_file, index=False)
            print(f"Statistics table saved to: {output_file}")

        return stats_table

    ####################################################################################################
    def volume_morpho(
        self,
        parcellations: list = None,
        lobes_grouping: str = "desikan",
    ) -> pd.DataFrame:
        """
        Compute volume measurements from FreeSurfer volumetric parcellations.

        Extracts volumetric measurements from specified FreeSurfer parcellations
        and returns organized DataFrame with volume values per region.

        Parameters
        ----------
        parcellations : list, optional
            List of parcellation names to compute volumes from. Default includes
            Desikan-Killiany, Destrieux, and DKT atlases combined with subcortical
            segmentation.

        lobes_grouping : str, optional
            Grouping method for lobar segmentation: 'desikan' or 'desikan+cingulate'.
            Default is 'desikan'.

        Returns
        -------
        pd.DataFrame
            DataFrame with volume measurements organized by parcellation atlas
            and brain region.

        Examples
        --------
        >>> # Compute volumes for default parcellations
        >>> vol_df = subject.volume_morpho()
        >>> print(f"Computed volumes for {len(vol_df)} regions")
        >>>
        >>> # Custom parcellations
        >>> vol_df = subject.volume_morpho(
        ...     parcellations=['desikan+aseg', 'dkt+aseg']
        ... )
        """

        from . import parcellationtools as parc

        # Initialize an empty DataFrame for results
        if parcellations is None:
            parcellations = ["desikan+aseg", "destrieux+aseg", "dkt+aseg"]
        df_vol = pd.DataFrame()

        # Iterate over each specified parcellation
        for volparc in parcellations:
            parc_file = self.fs_files["mri"]["parc"].get(volparc, None)
            if not parc_file or not os.path.isfile(parc_file):
                continue  # Skip missing parcellations

            # Load parcellation and compute volume table
            vol_parc = parc.Parcellation(parc_file=parc_file)
            vol_parc.load_colortable()
            df, _ = vol_parc.compute_volume_table(add_bids_entities=False)

            # Add identifying columns
            df.insert(4, "Atlas", volparc)

            # Concatenate results
            df_vol = pd.concat([df_vol, df], axis=0)

        df_vol.shape[0]

        return df_vol

    ####################################################################################################
    def surface_hemi_morpho(
        self, hemi: str = "lh", lobes_grouping: str = "desikan", verbose: bool = False
    ) -> pd.DataFrame:
        """
        Compute morphometric metrics for a hemisphere using cortical surface data.

        Extracts morphometric properties like thickness, surface area, and curvature
        from cortical surfaces, maps, and parcellations for the specified hemisphere.

        Parameters
        ----------
        hemi : str, optional
            Hemisphere to process: 'lh' or 'rh'. Default is 'lh'.

        lobes_grouping : str, optional
            Grouping method for lobar segmentation: 'desikan' or 'desikan+cingulate'.
            Default is 'desikan'.

        verbose : bool, optional
            Whether to print processing progress. Default is False.

        Returns
        -------
        pd.DataFrame
            DataFrame with morphometric measurements including thickness, area,
            curvature, and Euler characteristics organized by parcellation and region.

        Examples
        --------
        >>> # Process left hemisphere
        >>> lh_df = subject.surface_hemi_morpho(hemi='lh')
        >>> print(f"Extracted {len(lh_df)} morphometric measurements")
        >>>
        >>> # Process with verbose output
        >>> rh_df = subject.surface_hemi_morpho(
        ...     hemi='rh',
        ...     verbose=True
        ... )
        """

        from . import morphometrytools as morpho

        # Retrieve relevant FreeSurfer files
        parc_files_dict = self.fs_files["surf"][hemi]["parc"]
        metric_files_dict = self.fs_files["surf"][hemi]["map"]
        pial_surf = self.fs_files["surf"][hemi]["mesh"]["pial"]
        white_surf = self.fs_files["surf"][hemi]["mesh"]["white"]

        # Initialize DataFrame for results
        df_hemi = pd.DataFrame()

        # Group the Desikan regions into lobes. Without the Desikan parcellation the
        # lobar tables are left out
        lobar_obj = None
        desikan_parc = parc_files_dict.get("desikan", None)
        if desikan_parc and os.path.isfile(desikan_parc):
            # Print  Step 0: Grouping into lobes
            if verbose:
                print(" ")
                print("Step 0: Grouping into lobes")
                start_time = time.time()

            lobar_obj = AnnotParcellation(parc_file=desikan_parc).group_into_lobes(
                grouping=lobes_grouping
            )

            # Compute the elapsed time and print it
            if verbose:
                elapsed_time = time.time() - start_time
                print(f"Elapsed time: {elapsed_time:.2f} seconds")

        # The lobar tables and the Euler characteristics do not depend on the
        # parcellation: they are only computed with the first one
        first_parc = True

        # Iterate over parcellations
        if verbose:
            print(" ")
            print(
                f"Step 1: Computing morphometric metrics for the {hemi.upper()} hemisphere"
            )
        n_parc = len(parc_files_dict)
        cont_parc = 0
        for parc_name, parc_file in parc_files_dict.items():
            cont_parc += 1
            if not os.path.isfile(parc_file):
                continue  # Skip missing parcellations

            # Extract base name without extensions
            parc_base_name = ".".join(os.path.basename(parc_file).split(".")[1:-1])
            if parc_base_name == "aparc":
                parc_base_name = "desikan"
            elif parc_base_name == "aparc.a2009s":
                parc_base_name = "destrieux"
            elif parc_base_name == "aparc.DKTatlas":
                parc_base_name = "dkt"

            if verbose:
                print(" ")
                print(
                    f"    - Step 1.1: Surface-based metrics (Parcellation: {parc_base_name} [{cont_parc}/{n_parc}])"
                )

            df_metric = pd.DataFrame()

            # Compute mean thickness per region
            n_metrics = len(metric_files_dict)
            cont_metric = 0
            for metric_name, metric_file in metric_files_dict.items():
                if not os.path.isfile(metric_file):
                    continue

                cont_metric += 1
                if verbose:
                    print(
                        f"        - Metric: {metric_name} [{cont_metric}/{n_metrics+1}]"
                    )
                    start_time = time.time()

                # Compute lobar and regional metrics
                if first_parc and lobar_obj is not None:
                    df_lobes, _, _ = morpho.compute_reg_val_fromannot(
                        metric_file,
                        lobar_obj,
                        hemi,
                        metric=metric_name,
                        add_bids_entities=False,
                    )
                    df_lobes.insert(4, "Atlas", f"lobes_{lobes_grouping}")
                else:
                    df_lobes = pd.DataFrame()

                df_region, _, _ = morpho.compute_reg_val_fromannot(
                    metric_file,
                    parc_file,
                    hemi,
                    metric=metric_name,
                    include_global=False,
                    add_bids_entities=False,
                )
                df_region.insert(4, "Atlas", parc_base_name)

                # Concatenate results
                df_metric = pd.concat([df_metric, df_lobes, df_region], axis=0)
                if verbose:
                    elapsed_time = time.time() - start_time
                    print(f"        Elapsed time: {elapsed_time:.2f} seconds")

            # Compute surface area and Euler characteristic for both pial and white surfaces
            df_parc = pd.DataFrame()
            cont_metric += 1
            cont_euler = cont_metric + 1
            for surface, source_label in zip(
                [pial_surf, white_surf], ["pial", "white"], strict=False
            ):
                start_time = time.time()
                df_area_region, _ = morpho.compute_reg_area_fromsurf(
                    surface,
                    parc_file,
                    hemi,
                    include_global=False,
                    add_bids_entities=False,
                    surf_type=source_label,
                )

                df_area_region.insert(4, "Atlas", parc_base_name)

                if first_parc and lobar_obj is not None:
                    df_area_lobes, _ = morpho.compute_reg_area_fromsurf(
                        surface,
                        lobar_obj,
                        hemi,
                        surf_type=source_label,
                        add_bids_entities=False,
                    )
                    df_area_lobes.insert(4, "Atlas", f"lobes_{lobes_grouping}")
                else:
                    df_area_lobes = pd.DataFrame()

                if verbose:
                    print(
                        f"        - Metric: {source_label.capitalize()} Surface Area [{cont_metric}/{n_metrics+1}]"
                    )
                    elapsed_time = time.time() - start_time
                    print(f"        Elapsed time: {elapsed_time:.2f} seconds")

                # Compute Euler characteristic
                if first_parc:
                    start_time = time.time()
                    df_euler, _ = morpho.compute_euler_fromsurf(
                        surface, hemi, surf_type=source_label, add_bids_entities=False
                    )
                    df_euler.insert(4, "Atlas", "")

                    if verbose:
                        print(
                            f"        - Metric: Euler Characteristic for {source_label.capitalize()} Surface [{cont_euler}/{n_metrics+1}]"
                        )
                        elapsed_time = time.time() - start_time
                        print(f"        Elapsed time: {elapsed_time:.2f} seconds")
                else:
                    df_euler = pd.DataFrame()

                # Concatenate all the results
                df_parc = pd.concat(
                    [df_parc, df_area_lobes, df_area_region, df_euler], axis=0
                )

            # Read the stats file, when the subject has it
            df_stats_cortex = pd.DataFrame()
            stat_file = self.fs_files["stats"][hemi][parc_name]
            if stat_file:
                if verbose:
                    print(" ")
                    print(
                        f"    - Step 1.2: Metrics from Stats files (Parcellation: {parc_base_name})"
                    )
                    start_time = time.time()

                df_stats_cortex, _ = morpho.parse_freesurfer_cortex_stats(
                    stat_file, add_bids_entities=False
                )
                df_stats_cortex.insert(4, "Atlas", parc_base_name)

                if verbose:
                    elapsed_time = time.time() - start_time
                    print(f"        Elapsed time: {elapsed_time:.2f} seconds")

            # Merge morphometric and area metrics
            if not df_metric.empty:
                df_parc = pd.concat([df_parc, df_metric], axis=0)

            if not df_parc.empty:
                df_hemi = pd.concat([df_hemi, df_parc, df_stats_cortex], axis=0)

            first_parc = False

        return df_hemi

    ####################################################################################################
    @staticmethod
    def set_freesurfer_directory(fs_dir: str | Path = None):
        """
        Set up the FreeSurfer subjects directory and configure environment variables.

        Creates the FreeSurfer directory if it doesn't exist and sets the SUBJECTS_DIR
        environment variable. Used to ensure proper FreeSurfer environment setup.

        Parameters
        ----------
        fs_dir : str or Path, optional
            Path to FreeSurfer subjects directory. If None, extracts from SUBJECTS_DIR
            environment variable. Directory will be created if it doesn't exist.
            Default is None.

        Returns
        -------
        None
            The directory path is set in the SUBJECTS_DIR environment variable.

        Raises
        ------
        ValueError
            If fs_dir is None and SUBJECTS_DIR environment variable is not set.

        Examples
        --------
        >>> # Use environment variable
        >>> FreeSurferSubject.set_freesurfer_directory()
        >>>
        >>> # Set custom directory
        >>> FreeSurferSubject.set_freesurfer_directory('/data/freesurfer')
        >>> print(os.environ['SUBJECTS_DIR'])
        """

        # Set the FreeSurfer directory
        if fs_dir is None:
            if "SUBJECTS_DIR" not in os.environ:
                raise ValueError(
                    "The FreeSurfer directory must be set in the environment variables or passed as an argument"
                )
            else:
                fs_dir = os.environ["SUBJECTS_DIR"]

        # Create the directory if it does not exist
        fs_dir = Path(fs_dir)
        fs_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SUBJECTS_DIR"] = str(fs_dir)

    ####################################################################################################
    def annot2ind(
        self,
        ref_id: str,
        hemi: str,
        fs_annot: str | Path,
        ind_annot: str | Path,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        overwrite=False,
        verbose=False,
    ):
        """
        Map annotation parcellation from reference space to individual subject space.

        Uses FreeSurfer's mri_surf2surf to transfer parcellation labels from a reference
        subject to the individual subject's surface, followed by gap-filling to ensure
        complete cortical coverage.

        Parameters
        ----------
        ref_id : str
            FreeSurfer subject ID of the reference subject containing the source
            annotation file.

        hemi : str
            Hemisphere identifier: 'lh' or 'rh'.

        fs_annot : str or Path
            Path to source annotation file or basename. Can be full path or just
            the annotation name (e.g., 'aparc'). Also accepts GIFTI files (.gii).

        ind_annot : str or Path
            Path for output annotation file in individual subject space.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization. Default is None.

        overwrite : bool, optional
            overwrite processing even if output file exists. Default is False.

        verbose : bool, optional
            Print verbose messages about processing status. Default is False.

        Returns
        -------
        ind_annot : str
            Path to the created individual space annotation file.

        Raises
        ------
        FileNotFoundError
            If the source annotation file cannot be found in expected locations.

        RuntimeError
            If mri_surf2surf does not create the annotation.

        Notes
        -----
        The method performs the following steps:
        1. Converts GIFTI to annotation format if needed
        2. Uses mri_surf2surf for surface-to-surface mapping
        3. Applies gap-filling to ensure complete cortical labeling
        4. Handles containerized execution with proper volume mounting

        Examples
        --------
        >>> # Map Desikan-Killiany parcellation
        >>> output_file = subject.annot2ind(
        ...     ref_id='fsaverage',
        ...     hemi='lh',
        ...     fs_annot='aparc',
        ...     ind_annot='/output/lh.aparc.individual.annot'
        ... )
        >>>
        >>> # Using Docker container
        >>> output_file = subject.annot2ind(
        ...     ref_id='fsaverage',
        ...     hemi='rh',
        ...     fs_annot='/path/to/custom.annot',
        ...     ind_annot='/output/rh.custom.individual.annot',
        ...     cont_tech='docker',
        ...     cont_image='freesurfer/freesurfer:7.2.0'
        ... )
        """

        if isinstance(fs_annot, Path):
            fs_annot = str(fs_annot)

        if isinstance(ind_annot, Path):
            ind_annot = str(ind_annot)

        if not os.path.isfile(fs_annot) and not os.path.isfile(
            os.path.join(
                self.subjs_dir, ref_id, "label", hemi + "." + fs_annot + ".annot"
            )
        ):
            raise FileNotFoundError(
                f"Files {fs_annot} or {os.path.join(self.subjs_dir, ref_id, 'label', hemi + '.' + fs_annot + '.annot')} do not exist"
            )

        if not os.path.isfile(ind_annot) or overwrite:

            FreeSurferSubject.set_freesurfer_directory(self.subjs_dir)

            # GIFTI sources are converted to a temporary annotation file
            tmp_dir = None
            if fs_annot.endswith(".gii"):
                tmp_dir = tempfile.mkdtemp(prefix="annot_")
                tmp_annot = os.path.join(tmp_dir, "source.annot")
                AnnotParcellation.gii2annot(gii_file=fs_annot, annot_file=tmp_annot)
                fs_annot = tmp_annot

            # Create the folder if it does not exist
            temp_dir = os.path.dirname(ind_annot)
            temp_dir = Path(temp_dir)
            temp_dir.mkdir(parents=True, exist_ok=True)

            if cont_tech != "local":
                cmd_bashargs = ["echo", "$SUBJECTS_DIR"]
                cmd_cont = cltmisc.generate_container_command(
                    cmd_bashargs, cont_tech, cont_image
                )  # Generating container command
                out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
                subjs_dir_cont = out_cmd.stdout.split("\n")[0]
                dir_cad = self.subjs_dir + ":" + subjs_dir_cont

            # Moving the Annot to individual space
            cmd_bashargs = [
                "mri_surf2surf",
                "--srcsubject",
                ref_id,
                "--trgsubject",
                self.subj_id,
                "--hemi",
                hemi,
                "--sval-annot",
                fs_annot,
                "--tval",
                ind_annot,
            ]
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command

            # Bind the FreeSurfer subjects directory
            if cont_tech == "singularity":
                cmd_cont.insert(2, "--bind")
                cmd_cont.insert(3, dir_cad)
            elif cont_tech == "docker":
                cmd_cont.insert(2, "-v")
                cmd_cont.insert(3, dir_cad)

            if os.path.isfile(ind_annot):
                os.remove(ind_annot)

            try:
                subprocess.run(
                    cmd_cont,
                    stderr=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    text=True,
                )  # Running container command
            finally:
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

            if not os.path.isfile(ind_annot):
                raise RuntimeError(f"mri_surf2surf did not create {ind_annot}")

            # Correcting the parcellation file in order to refill the parcellation with the correct labels
            cort_parc = AnnotParcellation(parc_file=ind_annot)
            label_file = os.path.join(
                self.subjs_dir, self.subj_id, "label", hemi + ".cortex.label"
            )
            surf_file = os.path.join(
                self.subjs_dir, self.subj_id, "surf", hemi + ".inflated"
            )
            cort_parc.fill_parcellation(
                corr_annot=ind_annot, label_file=label_file, surf_file=surf_file
            )

        elif os.path.isfile(ind_annot) and not overwrite:
            # Print a message
            if verbose:
                print(
                    f"File {ind_annot} already exists. Use overwrite=True to overwrite it"
                )

        return ind_annot

    ####################################################################################################
    def gcs2ind(
        self,
        fs_gcs: str | Path,
        ind_annot: str | Path,
        hemi: str,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        overwrite=False,
        verbose=False,
    ):
        """
        Apply GCS classifier to generate individual subject parcellation.

        Uses FreeSurfer's mris_ca_label to apply a trained Gaussian Classifier Surface
        (GCS) file to the individual subject, creating subject-specific parcellation
        followed by gap-filling for complete coverage.

        Parameters
        ----------
        fs_gcs : str or Path
            Path to the FreeSurfer GCS (Gaussian Classifier Surface) file containing
            the trained classifier model.

        ind_annot : str or Path
            Path for output annotation file in individual subject space.

        hemi : str
            Hemisphere identifier: 'lh' or 'rh'.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization. Default is None.

        overwrite : bool, optional
            overwrite processing even if output file exists. Default is False.

        verbose : bool, optional
            Print verbose messages about processing status. Default is False.

        Returns
        -------
        ind_annot : str
            Path to the created individual space annotation file.

        Raises
        ------
        RuntimeError
            If mris_ca_label does not create the annotation.

        Notes
        -----
        The method performs the following steps:
        1. Uses mris_ca_label with cortex label and sphere registration
        2. Applies the GCS classifier to generate parcellation labels
        3. Performs gap-filling to ensure complete cortical coverage
        4. Handles containerized execution with proper volume mounting

        Requires the following FreeSurfer files for the individual subject:
        - cortex.label: Defines cortical vertices
        - sphere.reg: Spherical surface registration
        - Standard FreeSurfer directory structure

        Examples
        --------
        >>> # Apply Desikan-Killiany GCS classifier
        >>> output_file = subject.gcs2ind(
        ...     fs_gcs='/atlases/lh.aparc.gcs',
        ...     ind_annot='/output/lh.aparc.individual.annot',
        ...     hemi='lh'
        ... )
        >>>
        >>> # overwrite reprocessing with custom classifier
        >>> output_file = subject.gcs2ind(
        ...     fs_gcs='/custom/rh.custom_atlas.gcs',
        ...     ind_annot='/output/rh.custom.individual.annot',
        ...     hemi='rh',
        ...     overwrite=True,
        ...     verbose=True
        ... )
        """

        if isinstance(fs_gcs, Path):
            fs_gcs = str(fs_gcs)
        if isinstance(ind_annot, Path):
            ind_annot = str(ind_annot)

        if not os.path.isfile(ind_annot) or overwrite:

            FreeSurferSubject.set_freesurfer_directory(self.subjs_dir)

            # Create the folder if it does not exist
            temp_dir = os.path.dirname(ind_annot)
            temp_dir = Path(temp_dir)
            temp_dir.mkdir(parents=True, exist_ok=True)

            if cont_tech != "local":
                cmd_bashargs = ["echo", "$SUBJECTS_DIR"]
                cmd_cont = cltmisc.generate_container_command(
                    cmd_bashargs, cont_tech, cont_image
                )  # Generating container command
                out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
                subjs_dir_cont = out_cmd.stdout.split("\n")[0]
                dir_cad = self.subjs_dir + ":" + subjs_dir_cont

            # Moving the GCS to individual space
            cort_file = os.path.join(
                self.subjs_dir, self.subj_id, "label", hemi + ".cortex.label"
            )
            sph_file = os.path.join(
                self.subjs_dir, self.subj_id, "surf", hemi + ".sphere.reg"
            )

            cmd_bashargs = [
                "mris_ca_label",
                "-l",
                cort_file,
                self.subj_id,
                hemi,
                sph_file,
                fs_gcs,
                ind_annot,
            ]

            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command

            # Bind the FreeSurfer subjects directory
            if cont_tech == "singularity":
                cmd_cont.insert(2, "--bind")
                cmd_cont.insert(3, dir_cad)
            elif cont_tech == "docker":
                cmd_cont.insert(2, "-v")
                cmd_cont.insert(3, dir_cad)

            if os.path.isfile(ind_annot):
                os.remove(ind_annot)

            subprocess.run(
                cmd_cont,
                stderr=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                text=True,
            )  # Running container command

            if not os.path.isfile(ind_annot):
                raise RuntimeError(f"mris_ca_label did not create {ind_annot}")

            # Correcting the parcellation file in order to refill the parcellation with the correct labels
            cort_parc = AnnotParcellation(parc_file=ind_annot)
            label_file = os.path.join(
                self.subjs_dir, self.subj_id, "label", hemi + ".cortex.label"
            )
            surf_file = os.path.join(
                self.subjs_dir, self.subj_id, "surf", hemi + ".inflated"
            )
            cort_parc.fill_parcellation(
                corr_annot=ind_annot, label_file=label_file, surf_file=surf_file
            )

        elif os.path.isfile(ind_annot) and not overwrite:
            # Print a message
            if verbose:
                print(
                    f"File {ind_annot} already exists. Use overwrite=True to overwrite it"
                )

        return ind_annot

    ####################################################################################################
    def create_mid_surface(
        self,
        hemi: str | list[str] = ("lh", "rh"),
        fraction: float = 0.5,
        surf_name: str = "mid",
        overwrite: bool = False,
        verbose: bool = False,
    ) -> dict:
        """
        Create an intermediate surface between the white and pial surfaces.

        Each vertex is placed at ``(1 - fraction) * white + fraction * pial``.
        The volume geometry header of the white surface is copied to the output,
        so the new surface stays aligned with the subject's volumes.

        Parameters
        ----------
        hemi : str or list of str, optional
            Hemisphere(s) to process ('lh', 'rh'). Default is both.

        fraction : float, optional
            Position between white (0) and pial (1). Default is 0.5 (midthickness).

        surf_name : str, optional
            Output name; files are written to ``surf/{hemi}.{surf_name}``.
            Default is 'mid'.

        overwrite : bool, optional
            If True, overwrite existing output files. Default is False.

        verbose : bool, optional
            If True, print progress messages. Default is False.

        Returns
        -------
        dict
            Output file path for each processed hemisphere.

        Raises
        ------
        ValueError
            If ``hemi`` or ``fraction`` is invalid, or the white and pial meshes
            do not share the same topology.

        FileNotFoundError
            If the white or pial surface is missing.

        Examples
        --------
        >>> subj = FreeSurferSubject("bert")
        >>> subj.create_mid_surface()
        {'lh': '.../bert/surf/lh.mid', 'rh': '.../bert/surf/rh.mid'}
        >>> subj.create_mid_surface(hemi="lh", fraction=0.25, surf_name="infra")
        {'lh': '.../bert/surf/lh.infra'}
        """
        hemis = [hemi] if isinstance(hemi, str) else list(hemi)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {fraction}")

        surf_dir = os.path.join(self.subjs_dir, self.subj_id, "surf")
        out_files = {}

        for h in hemis:
            if h not in ("lh", "rh"):
                raise ValueError(f"hemi must be 'lh' or 'rh', got {h!r}")

            out_file = os.path.join(surf_dir, f"{h}.{surf_name}")
            out_files[h] = out_file

            if os.path.isfile(out_file) and not overwrite:
                if verbose:
                    print(f"{out_file} exists, skipping (overwrite=False)")
                continue

            meshes = self.fs_files["surf"][h]["mesh"]
            missing = [s for s in ("white", "pial") if not meshes.get(s)]
            if missing:
                raise FileNotFoundError(
                    f"Missing {h} {' and '.join(missing)} surface in {surf_dir}"
                )

            white_v, white_f, meta = nib.freesurfer.read_geometry(
                meshes["white"], read_metadata=True
            )
            pial_v, pial_f = nib.freesurfer.read_geometry(meshes["pial"])

            if white_v.shape != pial_v.shape or not np.array_equal(white_f, pial_f):
                raise ValueError(
                    f"{h}.white and {h}.pial do not share the same mesh topology"
                )

            mid_v = (1.0 - fraction) * white_v + fraction * pial_v
            nib.freesurfer.write_geometry(out_file, mid_v, white_f, volume_info=meta)

            # Keep the file index in sync
            meshes[surf_name] = out_file

            if verbose:
                print(f"Saved {out_file}")

        return out_files

    ####################################################################################################
    def surf2vol_from_files(
        self,
        hemi_parcs: list[str] | list[Path],
        out_vol: str | Path,
        gm_grow: int | str = "0",
        color_table: list | str = None,
        bool_native: bool = False,
        bool_mixwm: bool = False,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        overwrite: bool = False,
        verbose: bool = False,
    ):
        """
        Create volumetric parcellation from surface annotation files.

        Converts a surface parcellation given as files (one per hemisphere) to
        volumetric format, with the same options as ``surf2vol`` for label
        growing, white matter mixing and coordinate space selection. Unlike
        ``surf2vol``, the annotations do not need to be in the label folder of
        the subject: the files are read with ``AnnotParcellation``, saved there
        temporarily as ``lh.temp_atlas.annot`` and ``rh.temp_atlas.annot``, and
        converted with ``surf2vol``.

        Parameters
        ----------
        hemi_parcs : list[str] or list[Path]
            Paths to the annotation files of the left and right hemispheres, in
            this order. Any format read by ``AnnotParcellation`` can be used
            (.annot, GIFTI or .gcs). The annotations must be defined on the
            surfaces of this subject.

        out_vol : str or Path
            Path for output volumetric parcellation file.

        gm_grow : int or str, optional
            Amount in millimeters to grow gray matter labels into surrounding
            tissue. Can help fill gaps between surface and volume. Default is "0".

        color_table : list or str, optional
            Format(s) for saving color lookup table: 'tsv', 'lut', or list
            of both ['tsv', 'lut']. Default is None (no color table saved).

        bool_native : bool, optional
            If True, output parcellation in native subject space. If False,
            uses FreeSurfer's standard space. Default is False.

        bool_mixwm : bool, optional
            Mix cortical white matter growing with gray matter labels.
            Extends cortical labels into white matter regions. Default is False.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization. Default is None.

        overwrite : bool, optional
            overwrite processing even if output file exists. Default is False.

        verbose : bool, optional
            Print verbose messages about processing progress. Default is False.

        Returns
        -------
        out_vol : str
            Path to the created volumetric parcellation file.

        Raises
        ------
        ValueError
            If hemi_parcs is not a list with two files (left and right
            hemispheres).

        FileNotFoundError
            If one of the annotation files does not exist.

        RuntimeError
            If mri_aparc2aseg does not create the volume.

        Notes
        -----
        The color tables are saved next to the volume, with the extension of the
        volume (.nii.gz, .nii, .mgz or .mgh) replaced by .tsv or .lut.

        The temporary annotations are removed once the volume exists. If the
        conversion fails they are kept in the label folder of the subject, and
        they are replaced the next time the method is run.

        Examples
        --------
        >>> # Basic conversion of an annotation stored outside the subject folder
        >>> vol_file = subject.surf2vol_from_files(
        ...     hemi_parcs=['/atlases/lh.custom.annot', '/atlases/rh.custom.annot'],
        ...     out_vol='/output/custom_volume.mgz'
        ... )
        >>>
        >>> # With gray matter growing and color tables
        >>> vol_file = subject.surf2vol_from_files(
        ...     hemi_parcs=['/atlases/lh.custom.annot', '/atlases/rh.custom.annot'],
        ...     out_vol='/output/custom_volume.mgz',
        ...     gm_grow="2",
        ...     color_table=['tsv', 'lut'],
        ...     bool_mixwm=True
        ... )
        >>>
        >>> # Native space output
        >>> vol_file = subject.surf2vol_from_files(
        ...     hemi_parcs=['/atlases/lh.custom.annot', '/atlases/rh.custom.annot'],
        ...     out_vol='/output/custom_native.nii.gz',
        ...     bool_native=True,
        ...     overwrite=True
        ... )
        """
        # Verifying that both hemispheres are given (a single string would
        # otherwise be split into characters)
        if isinstance(hemi_parcs, (str, Path)) or len(hemi_parcs) != 2:
            raise ValueError(
                "hemi_parcs must be a list with the annotation files of the left "
                "and right hemispheres, in this order."
            )

        lh_path = str(hemi_parcs[0])
        rh_path = str(hemi_parcs[1])
        missing = [f for f in (lh_path, rh_path) if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(
                "The hemisphere annotation file(s) do not exist: " + ", ".join(missing)
            )

        lh_temp_path = os.path.join(
            self.subjs_dir, self.subj_id, "label", "lh.temp_atlas.annot"
        )
        rh_temp_path = os.path.join(
            self.subjs_dir, self.subj_id, "label", "rh.temp_atlas.annot"
        )

        lh_annot = AnnotParcellation(lh_path)
        rh_annot = AnnotParcellation(rh_path)

        # Saving the annotation files to the label folder
        lh_annot.save_annotation(lh_temp_path)
        rh_annot.save_annotation(rh_temp_path)

        ## Calling the volumetric conversion function with the temporary atlas
        out_vol = self.surf2vol(
            atlas="temp_atlas",
            out_vol=out_vol,
            gm_grow=gm_grow,
            color_table=color_table,
            bool_native=bool_native,
            bool_mixwm=bool_mixwm,
            cont_tech=cont_tech,
            cont_image=cont_image,
            overwrite=overwrite,
            verbose=verbose,
        )
        # Removing the temporary annotation files if the output volume was successfully created
        if os.path.exists(lh_temp_path) and os.path.isfile(out_vol):
            os.remove(lh_temp_path)
        if os.path.exists(rh_temp_path) and os.path.isfile(out_vol):
            os.remove(rh_temp_path)

        return out_vol

    ####################################################################################################
    def surf2vol(
        self,
        atlas: str | Path,
        out_vol: str | Path,
        gm_grow: int | str = "0",
        color_table: list | str = None,
        bool_native: bool = False,
        bool_mixwm: bool = False,
        cont_tech: str = "local",
        cont_image: str | Path = None,
        overwrite: bool = False,
        verbose: bool = False,
    ):
        """
        Create volumetric parcellation from surface annotation files.

        Converts surface-based parcellation annotations to volumetric format,
        with options for label growing, white matter mixing, and coordinate
        space selection.

        Parameters
        ----------
        atlas : str or Path
            Atlas identifier or name for the surface parcellation to convert.
            Should correspond to available annotation files for both hemispheres.

        out_vol : str or Path
            Path for output volumetric parcellation file.

        gm_grow : int or str, optional
            Amount in millimeters to grow gray matter labels into surrounding
            tissue. Can help fill gaps between surface and volume. Default is "0".

        color_table : list or str, optional
            Format(s) for saving color lookup table: 'tsv', 'lut', or list
            of both ['tsv', 'lut']. Default is None (no color table saved).

        bool_native : bool, optional
            If True, output parcellation in native subject space. If False,
            uses FreeSurfer's standard space. Default is False.

        bool_mixwm : bool, optional
            Mix cortical white matter growing with gray matter labels.
            Extends cortical labels into white matter regions. Default is False.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization. Default is None.

        overwrite : bool, optional
            overwrite processing even if output file exists. Default is False.

        verbose : bool, optional
            Print verbose messages about processing progress. Default is False.

        Returns
        -------
        out_vol : str
            Path to the created volumetric parcellation file.

        Raises
        ------
        RuntimeError
            If mri_aparc2aseg does not create the volume.

        Notes
        -----
        The color tables are saved next to the volume, with the extension of the
        volume (.nii.gz, .nii, .mgz or .mgh) replaced by .tsv or .lut.

        This method is particularly useful for:
        - Creating volumetric ROIs from surface parcellations
        - Bridging surface-based and volume-based analyses
        - Generating masks for volume-based connectivity analysis
        - Converting surface atlases to volume format for other software

        The process typically involves projecting surface labels onto the
        volumetric space, with optional growing and white matter integration
        to ensure comprehensive tissue coverage.

        Examples
        --------
        >>> # Basic surface-to-volume conversion
        >>> vol_file = subject.surf2vol(
        ...     atlas='aparc',
        ...     out_vol='/output/aparc_volume.mgz'
        ... )
        >>>
        >>> # With gray matter growing and color table
        >>> vol_file = subject.surf2vol(
        ...     atlas='aparc.a2009s',
        ...     out_vol='/output/destrieux_volume.mgz',
        ...     gm_grow="2",
        ...     color_table=['tsv', 'lut'],
        ...     bool_mixwm=True
        ... )
        >>>
        >>> # Native space output
        >>> vol_file = subject.surf2vol(
        ...     atlas='custom_atlas',
        ...     out_vol='/output/custom_native.nii.gz',
        ...     bool_native=True,
        ...     overwrite=True
        ... )
        """
        from . import parcellationtools as cltparc

        if isinstance(atlas, Path):
            atlas = str(atlas)
        if isinstance(out_vol, Path):
            out_vol = str(out_vol)

        FreeSurferSubject.set_freesurfer_directory(self.subjs_dir)

        if cont_tech != "local":
            cmd_bashargs = ["echo", "$SUBJECTS_DIR"]
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command
            out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
            subjs_dir_cont = out_cmd.stdout.split("\n")[0]
            dir_cad = self.subjs_dir + ":" + subjs_dir_cont

        if isinstance(gm_grow, int):
            gm_grow = str(gm_grow)

        if color_table is not None:
            if isinstance(color_table, str):
                color_table = [color_table]

            if not isinstance(color_table, list):
                raise ValueError(
                    "color_table must be a list or a string with its elements equal to tsv or lut"
                )

            # Check if the elements of the list are tsv or lut. If the elements are not tsv or lut delete them
            # Lower all the elements in the list
            color_table = cltmisc.filter_by_substring(
                color_table, ["tsv", "lut"], bool_case=False
            )

            # If the list is empty set its value to None
            if len(color_table) == 0:
                color_table = ["lut"]

            if cont_tech != "local":
                cmd_bashargs = ["echo", "$FREESURFER_HOME"]
                cmd_cont = cltmisc.generate_container_command(
                    cmd_bashargs, cont_tech, cont_image
                )  # Generating container command
                out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
                fslut_file_cont = os.path.join(
                    out_cmd.stdout.split("\n")[0], "FreeSurferColorLUT.txt"
                )
                tmp_name = str(uuid.uuid4())
                # "/tmp" here is a path *inside* the container image, not on the
                # host, so it must stay literal.
                cmd_bashargs = ["cp", "replace_cad", "/tmp/" + tmp_name]  # nosec B108
                cmd_cont = cltmisc.generate_container_command(
                    cmd_bashargs, cont_tech, cont_image
                )

                # Replace the element of the list equal to replace_cad by the path of the lut file
                cmd_cont = [w.replace("replace_cad", fslut_file_cont) for w in cmd_cont]
                subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)
                fslut_file = os.path.join("/tmp", tmp_name)  # nosec B108 - see above

                lut_dict = cltcol.ColorTableLoader.read_luttable(fslut_file)

                # Remove the temporary file
                os.remove(fslut_file)

            else:

                if not os.environ.get("FREESURFER_HOME"):
                    raise ValueError(
                        "FREESURFER_HOME must be set to find FreeSurferColorLUT.txt "
                        "when a color table is requested."
                    )
                fslut_file = os.path.join(
                    os.environ["FREESURFER_HOME"], "FreeSurferColorLUT.txt"
                )
                lut_dict = cltcol.ColorTableLoader.load_colortable(fslut_file)

            fs_codes = lut_dict["index"]
            fs_names = lut_dict["name"]
            fs_colors = lut_dict["color"]

        # Create the folder if it does not exist
        temp_dir = os.path.dirname(out_vol)
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        if not os.path.isfile(out_vol) or overwrite:

            if gm_grow == "0":

                cmd_bashargs = [
                    "mri_aparc2aseg",
                    "--s",
                    self.subj_id,
                    "--annot",
                    atlas,
                    "--hypo-as-wm",
                    "--new-ribbon",
                    "--o",
                    out_vol,
                ]

            elif gm_grow == "wm":
                cmd_bashargs = [
                    "mri_aparc2aseg",
                    "--s",
                    self.subj_id,
                    "--annot",
                    atlas,
                    "--labelwm",
                    "--hypo-as-wm",
                    "--new-ribbon",
                    "--o",
                    out_vol,
                ]

            else:
                # Creating the volumetric parcellation using the annot files
                cmd_bashargs = [
                    "mri_aparc2aseg",
                    "--s",
                    self.subj_id,
                    "--annot",
                    atlas,
                    "--wmparc-dmax",
                    gm_grow,
                    "--labelwm",
                    "--hypo-as-wm",
                    "--new-ribbon",
                    "--o",
                    out_vol,
                ]

            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command

            # Bind the FreeSurfer subjects directory
            if cont_tech == "singularity":
                cmd_cont.insert(2, "--bind")
                cmd_cont.insert(3, dir_cad)
            elif cont_tech == "docker":
                cmd_cont.insert(2, "-v")
                cmd_cont.insert(3, dir_cad)

            if os.path.isfile(out_vol):
                os.remove(out_vol)

            subprocess.run(
                cmd_cont,
                stderr=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                text=True,
            )  # Running container command

            if not os.path.isfile(out_vol):
                raise RuntimeError(f"mri_aparc2aseg did not create {out_vol}")

            if bool_native:

                # Moving the resulting parcellation from conform space to native
                self.conform2native(
                    mgz_conform=out_vol,
                    nii_native=out_vol,
                    overwrite=overwrite,
                    cont_tech=cont_tech,
                    cont_image=cont_image,
                )

            if bool_mixwm:

                # Substracting 2000 to the WM labels in order to mix them with the GM labels
                parc = cltparc.Parcellation(parc_file=out_vol)
                parc_vol = parc.data

                # Detect the values in parc_vol that are bigger than 3000 and smaller than 5000
                # and substrac 2000 from them
                mask = np.logical_and(parc_vol >= 3000, parc_vol < 5000)
                parc_vol[mask] = parc_vol[mask] - 2000
                parc.data = parc_vol
                parc.adjust_values()
                # Only the image: the color tables are written below, from the
                # annotation. A table written here would carry placeholder names
                # and block that export when overwrite is False.
                parc.save_parcellation(out_file=out_vol, lut_type=None)

            if color_table is not None:
                temp_iparc = nib.load(out_vol)

                # unique the values
                unique_vals = np.unique(temp_iparc.get_fdata())

                # Select only the values different from 0 that are lower than 1000 or higher than 5000
                unique_vals = unique_vals[unique_vals != 0]
                unique_vals = unique_vals[(unique_vals < 1000) | (unique_vals > 5000)]

                # print them as integer numbers
                unique_vals = unique_vals.astype(int)

                values, idx = cltmisc.ismember(fs_codes, unique_vals.tolist())

                # select the fs_names and fs_colors in the indexes idx
                selected_fs_code = [fs_codes[i] for i in idx]
                selected_fs_name = [fs_names[i] for i in idx]
                selected_fs_color = [fs_colors[i] for i in idx]

                selected_fs_color = cltcol.multi_rgb2hex(selected_fs_color)

                lh_ctx_parc = os.path.join(
                    self.subjs_dir, self.subj_id, "label", "lh." + atlas + ".annot"
                )
                rh_ctx_parc = os.path.join(
                    self.subjs_dir, self.subj_id, "label", "rh." + atlas + ".annot"
                )

                lh_obj = AnnotParcellation(parc_file=lh_ctx_parc)
                rh_obj = AnnotParcellation(parc_file=rh_ctx_parc)

                df_lh, out_tsv = lh_obj.export_to_tsv(
                    prefix2add="ctx-lh-", reg_offset=1000
                )
                df_rh, out_tsv = rh_obj.export_to_tsv(
                    prefix2add="ctx-rh-", reg_offset=2000
                )

                # As in aparc+aseg, the code of a cortical region is 1000 (lh) or 2000 (rh)
                # plus its position in the table of the annotation
                lh_ctx_code = (1000 + np.arange(len(df_lh))).tolist()
                rh_ctx_code = (2000 + np.arange(len(df_rh))).tolist()

                # Convert the column name of the dataframe to a list
                lh_ctx_name = df_lh["name"].tolist()
                rh_ctx_name = df_rh["name"].tolist()

                # Convert the column color of the dataframe to a list
                lh_ctx_color = df_lh["color"].tolist()
                rh_ctx_color = df_rh["color"].tolist()

                if gm_grow == "0" or bool_mixwm:
                    all_codes = selected_fs_code + lh_ctx_code + rh_ctx_code
                    all_names = selected_fs_name + lh_ctx_name + rh_ctx_name
                    all_colors = selected_fs_color + lh_ctx_color + rh_ctx_color

                else:

                    lh_wm_name = cltmisc.correct_names(
                        lh_ctx_name, replacements={"ctx-lh-": "wm-lh-"}
                    )
                    # Add 2000 to each element of the list lh_ctx_code to create the WM code
                    lh_wm_code = [x + 2000 for x in lh_ctx_code]

                    rh_wm_name = cltmisc.correct_names(
                        rh_ctx_name, replacements={"ctx-rh-": "wm-rh-"}
                    )
                    # Add 2000 to each element of the list lh_ctx_code to create the WM code
                    rh_wm_code = [x + 2000 for x in rh_ctx_code]

                    # Invert the colors lh_wm_color and rh_wm_color
                    ilh_wm_color = cltcol.invert_colors(lh_ctx_color)
                    irh_wm_color = cltcol.invert_colors(rh_ctx_color)

                    all_codes = (
                        selected_fs_code
                        + lh_ctx_code
                        + rh_ctx_code
                        + lh_wm_code
                        + rh_wm_code
                    )
                    all_names = (
                        selected_fs_name
                        + lh_ctx_name
                        + rh_ctx_name
                        + lh_wm_name
                        + rh_wm_name
                    )
                    all_colors = (
                        selected_fs_color
                        + lh_ctx_color
                        + rh_ctx_color
                        + ilh_wm_color
                        + irh_wm_color
                    )

                # Save the color table
                tsv_df = pd.DataFrame(
                    {
                        "index": np.asarray(all_codes),
                        "name": all_names,
                        "color": all_colors,
                    }
                )

                col_dict = {
                    "index": list(tsv_df["index"]),
                    "name": list(tsv_df["name"]),
                    "color": list(tsv_df["color"]),
                }
                col_obj = cltcol.ColorTableLoader(col_dict)
                if "tsv" in color_table:
                    out_file = _swap_volume_extension(out_vol, ".tsv")

                    col_obj.export(out_file, out_format="tsv", overwrite=overwrite)

                if "lut" in color_table:
                    out_file = _swap_volume_extension(out_vol, ".lut")

                    now = datetime.now()
                    date_time = now.strftime("%m/%d/%Y, %H:%M:%S")
                    headerlines = [
                        f"# $Id: {out_vol} {date_time} \n",
                        "{:<4} {:<50} {:>3} {:>3} {:>3} {:>3}".format(
                            "#No.", "Label Name:", "R", "G", "B", "A"
                        ),
                    ]

                    col_obj.export(
                        out_file,
                        out_format="lut",
                        headerlines=headerlines,
                        overwrite=overwrite,
                    )

        elif os.path.isfile(out_vol) and not overwrite:
            # Print a message
            if verbose:
                print(
                    f"File {out_vol} already exists. Use overwrite=True to overwrite it"
                )

        return out_vol

    ####################################################################################################
    def conform2native(
        self,
        mgz_conform: str | Path,
        nii_native: str | Path,
        interp_method: str = "nearest",
        cont_tech: str = "local",
        cont_image: str | Path = None,
        overwrite: bool = False,
    ):
        """
        Transform image from FreeSurfer conform space to native acquisition space.

        Uses FreeSurfer's mri_vol2vol to transform images from the standardized
        conform space (256³ isotropic) back to the original native acquisition
        space and dimensions.

        Parameters
        ----------
        mgz_conform : str or Path
            Path to input image in FreeSurfer conform space (typically .mgz format).

        nii_native : str or Path
            Path for output image in native acquisition space.

        interp_method : str, optional
            Interpolation method for resampling: 'nearest', 'trilinear', or 'cubic'.
            Use 'nearest' for label/segmentation images. Default is 'nearest'.

        cont_tech : str, optional
            Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

        cont_image : str or Path, optional
            Container image specification when using containerization. Default is None.

        overwrite : bool, optional
            overwrite processing even if output exists. If False, checks dimensions
            before deciding whether to reprocess. Default is False.

        Returns
        -------
        None
            Output file is created at the specified nii_native path.

        Raises
        ------
        FileNotFoundError
            If the required rawavg.mgz file (native space reference) doesn't exist.

        Notes
        -----
        This method is essential for bringing FreeSurfer processing results back
        to native space for integration with other analyses or visualization in
        original acquisition coordinates. The transformation uses the header
        information from rawavg.mgz as the target native space reference.

        Examples
        --------
        >>> # Convert parcellation to native space
        >>> subject.conform2native(
        ...     mgz_conform='/fs/mri/aparc+aseg.mgz',
        ...     nii_native='/output/aparc_native.nii.gz'
        ... )
        >>>
        >>> # Convert with trilinear interpolation
        >>> subject.conform2native(
        ...     mgz_conform='/fs/mri/T1.mgz',
        ...     nii_native='/output/T1_native.nii.gz',
        ...     interp_method='trilinear'
        ... )
        """
        if isinstance(mgz_conform, Path):
            mgz_conform = str(mgz_conform)

        if isinstance(nii_native, Path):
            nii_native = str(nii_native)

        if not os.path.isfile(mgz_conform):
            raise FileNotFoundError(f"File {mgz_conform} does not exist")

        raw_vol = os.path.join(self.subjs_dir, self.subj_id, "mri", "rawavg.mgz")
        tmp_raw = os.path.join(self.subjs_dir, self.subj_id, "tmp", "rawavg.nii.gz")

        # Get image dimensions
        if not os.path.isfile(raw_vol):
            raise FileNotFoundError(f"File {raw_vol} does not exist")

        os.makedirs(os.path.dirname(tmp_raw), exist_ok=True)
        cmd_bashargs = ["mri_convert", "-i", raw_vol, "-o", tmp_raw]
        cmd_cont = cltmisc.generate_container_command(
            cmd_bashargs, cont_tech, cont_image
        )  # Generating container command
        subprocess.run(
            cmd_cont, stdout=subprocess.PIPE, text=True
        )  # Running container command

        img = nib.load(tmp_raw)
        tmp_raw_hd = img.header["dim"]

        # Remove tmp_raw
        os.remove(tmp_raw)

        if not os.path.isfile(nii_native) or overwrite:
            # Moving the resulting parcellation from conform space to native
            raw_vol = os.path.join(self.subjs_dir, self.subj_id, "mri", "rawavg.mgz")

            cmd_bashargs = [
                "mri_vol2vol",
                "--mov",
                mgz_conform,
                "--targ",
                raw_vol,
                "--regheader",
                "--o",
                nii_native,
                "--no-save-reg",
                "--interp",
                interp_method,
            ]
            cmd_cont = cltmisc.generate_container_command(
                cmd_bashargs, cont_tech, cont_image
            )  # Generating container command
            subprocess.run(
                cmd_cont, stdout=subprocess.PIPE, text=True
            )  # Running container command

        elif os.path.isfile(nii_native) and not overwrite:
            # Print a message

            img = nib.load(nii_native)
            tmp_nii_hd = img.header["dim"]

            # Look if the dimensions are the same
            if all(tmp_raw_hd == tmp_nii_hd):
                print(f"File {nii_native} already exists and has the same dimensions")
                print(
                    f"File {nii_native} already exists. Use overwrite=True to overwrite it"
                )

            else:
                cmd_bashargs = [
                    "mri_vol2vol",
                    "--mov",
                    mgz_conform,
                    "--targ",
                    raw_vol,
                    "--regheader",
                    "--o",
                    nii_native,
                    "--no-save-reg",
                    "--interp",
                    interp_method,
                ]
                cmd_cont = cltmisc.generate_container_command(
                    cmd_bashargs, cont_tech, cont_image
                )  # Generating container command
                subprocess.run(
                    cmd_cont, stdout=subprocess.PIPE, text=True
                )  # Running container command

    #####################################################################################################
    def get_surface(self, hemi: str, surf_type: str):
        """
        Get the file path for a specific surface mesh.

        Returns the path to surface files organized in the fs_files structure
        based on hemisphere and surface type specifications.

        Parameters
        ----------
        hemi : str
            Hemisphere identifier: 'lh' or 'rh'.

        surf_type : str
            Surface type: 'pial', 'white', 'inflated', or 'sphere'.

        Returns
        -------
        surf_file : str
            Full path to the requested surface file.

        Raises
        ------
        ValueError
            If hemisphere is not 'lh' or 'rh'.

        ValueError
            If surf_type is not one of the valid surface types.

        Examples
        --------
        >>> # Get left hemisphere pial surface
        >>> pial_surf = subject.get_surface('lh', 'pial')
        >>> print(pial_surf)
        >>>
        >>> # Get right hemisphere white matter surface
        >>> white_surf = subject.get_surface('rh', 'white')
        """

        if hemi not in ["lh", "rh"]:
            raise ValueError("The hemisphere must be lh or rh")

        if surf_type not in ["pial", "white", "inflated", "sphere"]:
            raise ValueError("The surface type must be pial, white, inflated or sphere")

        surf_file = self.fs_files["surf"][hemi]["mesh"][surf_type]

        return surf_file

    ####################################################################################################
    def get_map(self, hemi: str, map_type: str):
        """
        Get the file path for a specific vertex-wise morphometric map.

        Returns the path to morphometric map files organized in the fs_files
        structure based on hemisphere and map type specifications.

        Parameters
        ----------
        hemi : str
            Hemisphere identifier: 'lh' or 'rh'.

        map_type : str
            Map type: 'curv', 'sulc', 'thickness', 'area', or 'volume'.

        Returns
        -------
        map_file : str
            Full path to the requested morphometric map file.

        Raises
        ------
        ValueError
            If hemisphere is not 'lh' or 'rh'.

        ValueError
            If map_type is not one of the valid morphometric map types.

        Examples
        --------
        >>> # Get left hemisphere cortical thickness
        >>> thickness_map = subject.get_map('lh', 'thickness')
        >>> print(thickness_map)
        >>>
        >>> # Get right hemisphere curvature
        >>> curv_map = subject.get_map('rh', 'curv')
        """

        if hemi not in ["lh", "rh"]:
            raise ValueError("The hemisphere must be lh or rh")

        if map_type not in ["curv", "sulc", "thickness", "area", "volume"]:
            raise ValueError(
                "The map type must be curv, sulc, thickness, area or volume"
            )

        map_file = self.fs_files["surf"][hemi]["map"][map_type]

        return map_file

    ####################################################################################################
    def get_annotation(self, hemi: str, annot_type: str):
        """
        Get the file path for a specific parcellation annotation.

        Returns the path to annotation files organized in the fs_files structure
        based on hemisphere and annotation type specifications.

        Parameters
        ----------
        hemi : str
            Hemisphere identifier: 'lh' or 'rh'.

        annot_type : str
            Annotation type: 'desikan', 'destrieux', or 'dkt'.

        Returns
        -------
        annot_file : str
            Full path to the requested annotation file.

        Raises
        ------
        ValueError
            If hemisphere is not 'lh' or 'rh'.

        ValueError
            If annot_type is not one of the valid annotation types.

        Examples
        --------
        >>> # Get left hemisphere Desikan-Killiany parcellation
        >>> aparc_file = subject.get_annotation('lh', 'desikan')
        >>> print(aparc_file)
        >>>
        >>> # Get right hemisphere Destrieux parcellation
        >>> destrieux_file = subject.get_annotation('rh', 'destrieux')
        """

        if hemi not in ["lh", "rh"]:
            raise ValueError("The hemisphere must be lh or rh")

        if annot_type not in ["desikan", "destrieux", "dkt"]:
            raise ValueError("The annotation type must be desikan, destrieux or dkt")

        annot_file = self.fs_files["surf"][hemi]["parc"][annot_type]

        return annot_file

    ####################################################################################################
    def generate_qc_webpage(
        self,
        n_slices: int | list | tuple = 7,
        overlay_alpha: float = 0.5,
        lut_file: str | Path = None,
        dpi: int = 150,
        surf_views: str | list = "8_views",
        stats_table: bool = True,
    ) -> str:
        """
        Generate a visual quality control report of the subject as a web page.

        Creates the folder ``qcqa`` inside the FreeSurfer folder of the subject
        with mosaic images of the main volumes, the metadata of the report and
        a web page that shows them::

            <subjs_dir>/<subj_id>/qcqa/
                index.html
                images/     T1.png, T1_brainmask.png, T1_wm.png, T1_surfaces.png,
                            T1_aparc+aseg.png, T1_aparc.a2009s+aseg.png,
                            T1_aparc.DKTatlas+aseg.png, thickness_pial.png,
                            curv_white.png, aparc_inflated.png,
                            aparc.a2009s_inflated.png
                metadata/   qc_metadata.json, one table of regions per parcellation
                            and <subj_id>_stats_table.csv

        The mosaics show the ``T1.mgz`` alone and overlaid with the binarized
        ``brainmask.mgz``, the binarized ``wm.mgz``, the lines where the white
        and pial surfaces intersect the slices and the three ``aparc*+aseg``
        parcellations, colored with the FreeSurfer color table. All the mosaics
        show the same slices. Four more figures, rendered with
        ``BrainPlotter.plot_hemispheres``, show the cortical thickness over the
        pial surfaces, the curvature over the white surfaces and the ``aparc``
        and ``aparc.a2009s`` annotations over the inflated surfaces. The files
        that do not exist are reported as missing in the web page, so the report
        can also be generated for subjects that are not completely processed.

        The web page also has a table of global measures (volumes of
        ``aseg.stats``, surface area of the ``aparc.stats``, mean cortical
        thickness computed from the thickness maps, and the holes and defects
        of the surfaces before the topology correction, read from
        ``recon-all.log``) and a rating widget:
        each figure and the subject can be rated as pass, doubtful or fail, with
        comments, and the rating is downloaded as a JSON file.

        Parameters
        ----------
        n_slices : int, list or tuple, optional
            Number of slices in each orientation. An integer is used for the
            three orientations; a sequence of three integers gives the number
            of slices along X (sagittal), Y (coronal) and Z (axial). An
            orientation with 0 slices is left out. Default is 7.

        overlay_alpha : float, optional
            Opacity of the overlays, between 0 (transparent) and 1 (opaque).
            The masks are drawn with half this opacity and a solid outline.
            Default is 0.5.

        lut_file : str or Path, optional
            Color table of the parcellations. If None, uses
            ``$FREESURFER_HOME/FreeSurferColorLUT.txt``. Default is None.

        dpi : int, optional
            Resolution of the figures, which are 14 inches wide. Default is 150.

        surf_views : str or list, optional
            Views of the hemispheres in the thickness and curvature figures:
            a layout or a list of views of ``BrainPlotter.plot_hemispheres``.
            Default is "8_views".

        stats_table : bool, optional
            If True, the morphometry table of the subject (see
            :func:`create_subject_stats_table`) is saved in the ``metadata``
            folder and shown in the web page: the thickness and surface areas
            of the lobes, and a table with all the regional measures that can
            be filtered and sorted. An existing table is reused unless the
            ``aseg.stats`` of the subject is newer. Default is True.

        Returns
        -------
        html_file : str
            Path to the generated ``index.html``.

        Raises
        ------
        ValueError
            If ``n_slices`` or ``overlay_alpha`` are not valid, if the folder of
            the subject is not a FreeSurfer output folder (see
            :func:`is_fs_output`), or if the color table is needed and neither
            ``lut_file`` nor ``FREESURFER_HOME`` are set.

        FileNotFoundError
            If the subject has no ``T1.mgz`` or the color table does not exist.

        Notes
        -----
        The processing status is checked again (``get_proc_status``) so the
        report shows the current status of the subject.

        The slices are equally spaced inside the brain mask (inside the head if
        there is no brain mask) and are displayed in neurological convention
        (the left hemisphere on the left of the image).

        The curvature is displayed between its 2nd and 98th percentiles, with a
        scale symmetric around zero, and the thickness over its whole range.
        The parcellations over the inflated surfaces use the "4_views" layout.

        With ``stats_table`` the global measures that the morphometry table
        has (intracranial, brain, gray and white matter volumes, surface areas
        and mean thickness) are taken from it, so the web page and the table
        agree. If the table cannot be computed (it needs a processed subject),
        the error is reported in the web page.

        The figures of the surfaces need a working PyVista off-screen
        renderer. If the rendering fails, the error is reported in the web page
        and the rest of the report is still generated.

        Examples
        --------
        >>> subject = FreeSurferSubject('sub-001')
        >>> html_file = subject.generate_qc_webpage()
        >>>
        >>> # 5 sagittal, 8 coronal and 10 axial slices
        >>> html_file = subject.generate_qc_webpage(n_slices=(5, 8, 10))
        """

        # Imported here because parcellationtools imports this module
        from . import parcellationtools as cltparc

        n_per_axis = fsutils.qc_parse_n_slices(n_slices)

        # Names and units of the maps, as defined in config/config.json
        thick_name, thick_units = fsutils.qc_metric_label("thickness")
        curv_name, curv_units = fsutils.qc_metric_label("curv")

        if not 0 <= overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be between 0 and 1")

        subj_dir = os.path.join(self.subjs_dir, self.subj_id)
        if not is_fs_output(subj_dir):
            raise ValueError(
                f"{subj_dir} is not the output folder of a FreeSurfer subject "
                "(see is_fs_output)"
            )

        # Current processing status (it also looks for the files again)
        self.get_proc_status()

        t1_file = self.fs_files["mri"]["T1"]
        if not t1_file:
            raise FileNotFoundError(
                f"The subject {self.subj_id} has no T1.mgz in "
                f"{os.path.join(subj_dir, 'mri')}"
            )

        qc_dir = os.path.join(subj_dir, "qcqa")
        img_dir = os.path.join(qc_dir, "images")
        meta_dir = os.path.join(qc_dir, "metadata")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)

        # Background image, reoriented to RAS and scaled to 0-255
        t1_img = nib.load(t1_file)
        t1, affine = fsutils.qc_to_ras(
            np.asarray(t1_img.dataobj, dtype=np.float32), t1_img.affine
        )
        zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
        voxel_volume = float(np.prod(zooms))

        positive = t1[t1 > 0]
        vmax = float(np.percentile(positive, 99.5)) if positive.size else 1.0
        gray = (np.clip(t1 / vmax, 0, 1) * 255).astype(np.uint8)
        head = gray > 12

        def load_ras(vol_file):
            """Volume in the same orientation as the T1, or None if the grids differ."""
            img = nib.load(vol_file)
            data, _ = fsutils.qc_to_ras(np.asarray(img.dataobj), img.affine)
            return data if data.shape == t1.shape else None

        layers = [
            {
                "id": "T1",
                "title": "T1-weighted image",
                "kind": "anatomical",
                "file": t1_file,
                "description": "Intensity normalized T1 (T1.mgz). Check for motion, "
                "ringing or ghosting artifacts, and that the white matter is homogeneous.",
            },
            {
                "id": "brainmask",
                "title": "Brain mask",
                "kind": "mask",
                "color": (255, 59, 48),
                "file": self.fs_files["mri"]["brainmask"],
                "description": "Outline of the binarized brainmask.mgz. Check that no "
                "skull or dura is left inside the mask and that no cortex or "
                "cerebellum was removed.",
            },
            {
                "id": "wm",
                "title": "White matter mask",
                "kind": "mask",
                "color": (46, 155, 255),
                "file": self.fs_files["mri"]["parc"]["wm"],
                "description": "Outline of the binarized wm.mgz, the volume the white "
                "surfaces are built from. Check that it follows the white matter and "
                "does not leak into the gray matter or the dura.",
            },
            {
                "id": "surfaces",
                "title": "White and pial surfaces",
                "kind": "contours",
                "image": "T1_surfaces.png",
                "files": {
                    f"{hemi}.{surf}": self.fs_files["surf"][hemi]["mesh"][surf]
                    for surf in ("white", "pial")
                    for hemi in ("lh", "rh")
                },
                "description": "Intersection of the white (yellow) and pial (red) "
                "surfaces with the slices. Check that the white surface follows the "
                "boundary between white and gray matter and that the pial surface "
                "follows the outer boundary of the cortex without including dura or skull.",
            },
            {
                "id": "aparc+aseg",
                "title": "Desikan-Killiany parcellation",
                "kind": "parcellation",
                "file": self.fs_files["mri"]["parc"]["desikan+aseg"],
                "description": "aparc+aseg.mgz. Check that the cortical ribbon follows "
                "the gray matter and that the subcortical structures are well delineated.",
            },
            {
                "id": "aparc.a2009s+aseg",
                "title": "Destrieux parcellation",
                "kind": "parcellation",
                "file": self.fs_files["mri"]["parc"]["destrieux+aseg"],
                "description": "aparc.a2009s+aseg.mgz. Gyri and sulci of the Destrieux "
                "atlas together with the subcortical segmentation.",
            },
            {
                "id": "aparc.DKTatlas+aseg",
                "title": "Desikan-Killiany-Tourville parcellation",
                "kind": "parcellation",
                "file": self.fs_files["mri"]["parc"]["dkt+aseg"],
                "description": "aparc.DKTatlas+aseg.mgz. Cortical regions of the DKT "
                "atlas together with the subcortical segmentation.",
            },
            {
                "id": "thickness",
                "title": thick_name,
                "kind": "surface_map",
                "image": "thickness_pial.png",
                "surface": "pial",
                "map": "thickness",
                "map_file": "{hemi}.thickness",
                "group": "map",
                "plot": {
                    "range_min": 0.01,
                    "colormap": "viridis",
                    "colorbar_title": f"{thick_name} ({thick_units})",
                },
                "description": f"{thick_name} ({thick_units}) over the pial surfaces. The "
                "vertices without thickness, such as the medial wall, are gray. Check "
                "for implausible patches of very thin or very thick cortex.",
            },
            {
                "id": "curvature",
                "title": curv_name,
                "kind": "surface_map",
                "image": "curv_white.png",
                "surface": "white",
                "map": "curv",
                "map_file": "{hemi}.curv",
                "group": "map",
                "plot": {
                    "colormap": "RdBu_r",
                    "colorbar_title": f"{curv_name} ({curv_units})",
                },
                "description": f"{curv_name} ({curv_units}) over the white surfaces: sulci "
                "are positive and gyri negative. The colors cover the 2nd to 98th "
                "percentiles of the map, symmetric around zero. Check for holes, "
                "handles, spikes or flat patches in the folding pattern.",
            },
            {
                "id": "aparc",
                "title": "Desikan-Killiany parcellation on the inflated surface",
                "kind": "surface_annot",
                "image": "aparc_inflated.png",
                "surface": "inflated",
                "map": "desikan",
                "map_file": "{hemi}.aparc.annot",
                "group": "parc",
                "plot": {},
                "description": "aparc annotation over the inflated surfaces. Check "
                "that the regions are complete, in their expected place and similar "
                "in both hemispheres.",
            },
            {
                "id": "aparc.a2009s",
                "title": "Destrieux parcellation on the inflated surface",
                "kind": "surface_annot",
                "image": "aparc.a2009s_inflated.png",
                "surface": "inflated",
                "map": "destrieux",
                "map_file": "{hemi}.aparc.a2009s.annot",
                "group": "parc",
                "plot": {},
                "description": "aparc.a2009s annotation over the inflated surfaces. "
                "Check that the gyri and sulci are complete, in their expected place "
                "and similar in both hemispheres.",
            },
        ]
        for layer in layers:
            if layer["kind"] in ("surface_map", "surface_annot"):
                surf_files = self.fs_files["surf"]
                layer["files"] = {}
                for hemi in ("lh", "rh"):
                    layer["files"][f"{hemi}.{layer['surface']}"] = surf_files[hemi][
                        "mesh"
                    ][layer["surface"]]
                for hemi in ("lh", "rh"):
                    layer["files"][layer["map_file"].format(hemi=hemi)] = surf_files[
                        hemi
                    ][layer["group"]][layer["map"]]
            elif "files" not in layer:
                layer["files"] = {layer["id"] + ".mgz": layer["file"]}
                layer["image"] = (
                    "T1.png" if layer["id"] == "T1" else f"T1_{layer['id']}.png"
                )

        # The slices are selected inside the brain when the brain mask exists
        brain = None
        if layers[1]["file"]:
            brain = load_ras(layers[1]["file"])
        reference = brain > 0 if brain is not None and (brain > 0).any() else head

        crop = fsutils.qc_bbox(head, pad=4)
        slices = {}
        for axis, (name, n_axis) in enumerate(zip("xyz", n_per_axis, strict=True)):
            lo, hi = fsutils.qc_bbox(reference)[axis]
            index = np.unique(
                np.round(np.linspace(lo, hi, n_axis + 2)[1:-1]).astype(int)
            )
            center = (np.array(t1.shape) - 1) / 2.0
            coords = []
            for i in index:
                voxel = center.copy()
                voxel[axis] = i
                coords.append(round(float((affine @ np.append(voxel, 1))[axis]), 1))
            slices[name] = {"voxel": [int(i) for i in index], "mm": coords}

        # Transform from the coordinates of the surfaces to the voxels of the RAS volume
        ornt = nib.orientations.io_orientation(t1_img.affine)
        surf2vox = np.linalg.inv(
            nib.orientations.inv_ornt_aff(ornt, t1_img.shape[:3])
        ) @ np.linalg.inv(t1_img.header.get_vox2ras_tkr())

        def save_mosaic(out_file, labels=None, rgb_lut=None, color=None, meshes=()):
            panels = []
            for axis, name in enumerate("xyz"):
                row = []
                for i, mm in zip(
                    slices[name]["voxel"], slices[name]["mm"], strict=True
                ):
                    rgb = fsutils.qc_get_slice(gray, axis, i, crop)
                    if labels is None:
                        rgb = np.repeat(rgb[..., None], 3, axis=2)
                    else:
                        rgb = fsutils.qc_blend(
                            rgb,
                            fsutils.qc_get_slice(labels, axis, i, crop),
                            overlay_alpha,
                            rgb_lut=rgb_lut,
                            color=color,
                        )
                    lines = [
                        (
                            fsutils.qc_slice_mesh(vertices, faces, axis, i, crop),
                            line_color,
                        )
                        for vertices, faces, line_color in meshes
                    ]
                    row.append((rgb, f"{name} = {mm:g}", lines))
                panels.append(row)
            fsutils.qc_save_mosaic(panels, zooms, out_file, dpi=dpi)

        reportlets = []
        legends = {}
        used_lut = None
        for layer in layers:
            image = layer["image"]
            report = {
                "id": layer["id"],
                "title": layer["title"],
                "kind": layer["kind"],
                "description": layer["description"],
                "source_files": [f for f in layer["files"].values() if f],
                "image": None,
                "status": "ok",
            }
            reportlets.append(report)

            not_found = [name for name, f in layer["files"].items() if not f]
            if not_found:
                report["status"] = "missing"
                report["note"] = "Not found in the subject folder: " + ", ".join(
                    not_found
                )
                continue

            out_file = os.path.join(img_dir, image)

            if layer["kind"] == "anatomical":
                save_mosaic(out_file)

            elif layer["kind"] == "mask":
                data = brain if layer["id"] == "brainmask" else load_ras(layer["file"])
                if data is None:
                    report["status"] = "error"
                    report["note"] = "The volume is not in the same grid as the T1.mgz."
                    continue
                mask = data > 0
                report["volume_cm3"] = round(float(mask.sum()) * voxel_volume / 1000, 2)
                save_mosaic(out_file, labels=mask, color=layer["color"])

            elif layer["kind"] == "contours":
                meshes = []
                for name, surf_file in layer["files"].items():
                    vertices, faces = nib.freesurfer.read_geometry(surf_file)
                    vertices = vertices @ surf2vox[:3, :3].T + surf2vox[:3, 3]
                    line_color = "#ffd60a" if name.endswith("white") else "#ff453a"
                    meshes.append((vertices, faces, line_color))
                save_mosaic(out_file, meshes=meshes)

            elif layer["kind"] in ("surface_map", "surface_annot"):
                views, window_size = "4_views", (14 * dpi, int(7.5 * dpi))
                if layer["kind"] == "surface_map":
                    views, window_size = surf_views, (14 * dpi, 6 * dpi)
                    means, all_values = {}, []
                    for hemi in ("lh", "rh"):
                        values = nib.freesurfer.read_morph_data(
                            layer["files"][layer["map_file"].format(hemi=hemi)]
                        )
                        all_values.append(values)
                        if layer["map"] == "thickness":
                            values = values[values != 0]
                        means[hemi] = (
                            round(float(values.mean()), 3) if values.size else None
                        )
                    report["mean"] = means

                    if layer["map"] == "curv":
                        # Robust and symmetric limits: a few extreme vertices would
                        # otherwise take the whole color scale
                        limit = float(
                            np.abs(
                                np.percentile(np.concatenate(all_values), [2, 98])
                            ).max()
                        )
                        if limit > 0:
                            layer["plot"].update(vmin=-limit, vmax=limit)
                            report["color_limits"] = [round(-limit, 4), round(limit, 4)]
                try:
                    fsutils.qc_plot_surface_map(layer, out_file, views, window_size)
                except Exception as e:
                    report["status"] = "error"
                    report["note"] = f"The surfaces could not be rendered: {e}"
                    continue

            else:
                if used_lut is None:
                    used_lut = fsutils.qc_find_lut(lut_file)
                parc = cltparc.Parcellation(layer["file"], color_table=used_lut)
                data, _ = fsutils.qc_to_ras(parc.data, parc.affine)
                if data.shape != t1.shape:
                    report["status"] = "error"
                    report["note"] = "The volume is not in the same grid as the T1.mgz."
                    continue

                # Color of each label (white for the labels that are not in the table)
                counts = np.bincount(data.ravel())
                rgb_lut = np.full((counts.size, 3), 255, dtype=np.float32)
                colors = cltcol.harmonize_colors(parc.color, output_format="hex")
                for code, hex_color in zip(parc.index, colors, strict=True):
                    rgb_lut[code] = [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]

                table = pd.DataFrame(
                    {
                        "index": parc.index,
                        "name": parc.name,
                        "color": list(colors),
                        "nvoxels": [int(counts[c]) for c in parc.index],
                        "volume_mm3": [
                            round(float(counts[c]) * voxel_volume, 2)
                            for c in parc.index
                        ],
                    }
                )
                table_file = os.path.join(meta_dir, f"{layer['id']}_regions.tsv")
                table.to_csv(table_file, sep="\t", index=False)

                present = np.nonzero(counts)[0]
                unlisted = sorted(set(present[present != 0].tolist()) - set(parc.index))
                report["n_regions"] = len(parc.index)
                report["regions_table"] = f"metadata/{os.path.basename(table_file)}"
                report["labels_not_in_color_table"] = unlisted
                legends[layer["id"]] = table

                save_mosaic(out_file, labels=data, rgb_lut=rgb_lut)

            report["image"] = f"images/{image}"

        # Global measures of the stats files and topology of the surfaces
        stats = self.fs_files["stats"]
        aseg_measures = fsutils.qc_read_stats_measures(stats["global"]["aseg"])
        aparc_measures = {
            hemi: fsutils.qc_read_stats_measures(stats[hemi]["desikan"])
            for hemi in ("lh", "rh")
        }
        mean_thickness = fsutils.qc_subject_mean_thickness(self)

        # Morphometry table of the subject. Its measures replace the ones above
        stats_info = {"status": "disabled", "file": None}
        lobes, regions = [], None
        if stats_table:
            table_file = os.path.join(meta_dir, f"{self.subj_id}_stats_table.csv")
            try:
                table = fsutils.qc_stats_table(self, table_file)
                table_aseg, table_aparc, table_thickness = (
                    fsutils.qc_measures_from_table(table)
                )
                lobes = fsutils.qc_lobes_table(table)
                regions = fsutils.qc_regions_data(table)
            except Exception as e:
                stats_info = {
                    "status": "error",
                    "file": None,
                    "note": f"The morphometry table could not be computed: {e}",
                }
            else:
                aseg_measures.update(table_aseg)
                for hemi in ("lh", "rh"):
                    aparc_measures[hemi].update(table_aparc[hemi])
                mean_thickness.update(table_thickness)
                stats_info = {
                    "status": "ok",
                    "file": f"metadata/{os.path.basename(table_file)}",
                    "n_rows": int(len(table)),
                }

        measures = fsutils.qc_global_measures(
            aseg=aseg_measures,
            aparc=aparc_measures,
            topology=fsutils.qc_read_topology(
                os.path.join(subj_dir, "scripts", "recon-all.log"),
                os.path.join(subj_dir, "surf"),
            ),
            mean_thickness=mean_thickness,
        )

        metadata = {
            "subject_id": self.subj_id,
            "subjects_dir": os.path.abspath(self.subjs_dir),
            "processing_status": self.pstatus,
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "freesurfer_version": fsutils.qc_read_text(
                os.path.join(subj_dir, "scripts", "build-stamp.txt")
            ),
            "recon_all_last_log_line": fsutils.qc_read_text(
                os.path.join(subj_dir, "scripts", "recon-all.log"), last_line=True
            ),
            "files_found": dict(self.fs_files_count),
            "measures": measures,
            "stats_table": stats_info,
            "lobes": lobes,
            "t1": {
                "file": t1_file,
                "dimensions": [int(s) for s in t1_img.shape[:3]],
                "voxel_size_mm": [
                    round(float(z), 3) for z in t1_img.header.get_zooms()[:3]
                ],
                "display_range": [0.0, round(vmax, 2)],
            },
            "n_slices": dict(zip("xyz", n_per_axis, strict=True)),
            "slices": slices,
            "overlay_alpha": overlay_alpha,
            "color_table": str(used_lut) if used_lut else None,
            "reportlets": reportlets,
        }

        with open(os.path.join(meta_dir, "qc_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        html_file = os.path.join(qc_dir, "index.html")
        with open(html_file, "w", encoding="utf-8") as f:
            f.write(fsutils.qc_build_html(metadata, legends, regions))

        return html_file


def _swap_volume_extension(path: str, new_ext: str) -> str:
    """Replace the extension of a volume (.nii.gz, .nii, .mgz or .mgh) by another one."""
    for ext in (".nii.gz", ".nii", ".mgz", ".mgh"):
        if path.lower().endswith(ext):
            return path[: -len(ext)] + new_ext
    return path + new_ext


####################################################################################################
####################################################################################################
############                                                                            ############
############                                                                            ############
############   Section 3: Other methods to work with FreeSurfer-based data structure    ############
############                                                                            ############
############                                                                            ############
####################################################################################################
####################################################################################################
def create_subject_stats_table(
    subj_id: str,
    subjs_dir: str | Path = None,
    out_tab_file: str | Path = None,
    add_bids_entities: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Create the morphometry stats table of a single FreeSurfer subject.

    Parameters
    ----------
    subj_id : str
        The subject ID for which to create the table.

    subjs_dir : str or Path, optional
        The directory containing the FreeSurfer subjects. If None, the
        SUBJECTS_DIR environment variable is used.

    out_tab_file : str or Path, optional
        If provided, the path where the table is saved. If None, the table is
        not saved to disk.

    add_bids_entities : bool, optional
        If True, adds BIDS entities to the table. Default is False.

    overwrite : bool, optional
        What to do when ``out_tab_file`` already exists. If False (default), the
        existing table is loaded and returned without recomputing it, and the
        subject folder is not checked. If True, the table is recomputed and the
        file is overwritten. Ignored when ``out_tab_file`` is None.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the morphometry table for the subject.

    Raises
    ------
    ValueError
        If no subjects directory is available, if it is not a valid directory,
        or if the subject is not a valid FreeSurfer subject.

    Examples
    --------
    >>> df = create_subject_stats_table('bert', '/opt/freesurfer/subjects')
    >>> df = create_subject_stats_table(
    ...     'sub-01_ses-M00',
    ...     '/data/freesurfer',
    ...     out_tab_file='/data/stats/sub-01_ses-M00_desc-statstable_morphometry.csv',
    ...     add_bids_entities=True,
    ...     overwrite=True,
    ... )
    """
    # Resolve the output file and reuse an existing table unless overwrite is True.
    # This is done first, so an existing table can be loaded even when the
    # FreeSurfer subject folder is not available.
    if out_tab_file is not None:
        if not isinstance(out_tab_file, (str, Path)):
            raise ValueError(
                "out_tab_file should be a string or Path representing the file path."
            )
        out_tab_file = str(out_tab_file)

        if os.path.isfile(out_tab_file) and not overwrite:
            return pd.read_csv(out_tab_file, sep=None, engine="python")

    # Resolve the subjects directory
    if subjs_dir is None:
        subjs_dir = os.environ.get("SUBJECTS_DIR")
        if subjs_dir is None:
            raise ValueError(
                "Pass subjs_dir or set the SUBJECTS_DIR environment variable."
            )
    subjs_dir = str(subjs_dir)

    if not os.path.isdir(subjs_dir):
        raise ValueError(
            f"The provided subjs_dir '{subjs_dir}' is not a valid directory."
        )

    # Check the subject
    if not isinstance(subj_id, str):
        raise ValueError("subj_id should be a string representing the subject ID.")

    subj_path = os.path.join(subjs_dir, subj_id)
    if not os.path.isdir(subj_path):
        raise ValueError(
            f"The subject ID '{subj_id}' does not exist in the directory '{subjs_dir}'."
        )
    if not os.path.isdir(os.path.join(subj_path, "mri")):
        raise ValueError(
            f"The subject ID '{subj_id}' is not a valid FreeSurfer directory."
        )

    # Create the output folder
    if out_tab_file is not None:
        out_dir = os.path.dirname(out_tab_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    # Load the Subject object and create the table
    subject = FreeSurferSubject(subj_id, subjs_dir)
    df = subject.create_stats_table(
        output_file=out_tab_file, add_bids_entities=add_bids_entities
    )
    return df


#####################################################################################################
def process_subject(
    fs_fullid: str,
    fs_subject_dir: str | Path,
    out_folder: str | Path,
    overwrite: bool = False,
) -> tuple:
    """
    Process a single subject and return the result.

    The output folder follows the BIDS entities found in the subject ID:

    - ``sub-01_ses-M00`` -> ``<out_folder>/sub-01/ses-M00/stats/``
    - ``sub-01``         -> ``<out_folder>/sub-01/stats/``
    - ``bert``           -> ``<out_folder>/bert/stats/``

    The table is named ``<fs_fullid>_desc-statstable_morphometry.csv``. BIDS
    entities are added to the table only when the subject ID is BIDS-formatted.

    Parameters
    ----------
    fs_fullid : str
        The full subject ID (BIDS-formatted or not).

    fs_subject_dir : str or Path
        The FreeSurfer subjects directory.

    out_folder : str or Path
        The output folder for stats tables.

    overwrite : bool, optional
        If False (default), subjects whose table already exists are skipped.
        If True, their table is recomputed and overwritten.

    Returns
    -------
    tuple
        (subject_id, success_status, message). The message is None when the
        table was created, 'File already exists - skipped' when an existing
        table was kept, 'Overwritten' when an existing table was recomputed,
        and the error description when processing failed.
    """
    fs_subject_dir = str(fs_subject_dir)
    out_folder = str(out_folder)

    try:
        entities = cltbids.str2entity(fs_fullid) or {}
        is_bids = "sub" in entities

        if is_bids:
            path_parts = ["sub-" + entities["sub"]]
            if "ses" in entities:
                path_parts.append("ses-" + entities["ses"])
        else:
            path_parts = [fs_fullid]

        subj_out_folder = os.path.join(out_folder, *path_parts, "stats")
        out_tab_file = os.path.join(
            subj_out_folder, fs_fullid + "_desc-statstable_morphometry.csv"
        )

        file_exists = os.path.isfile(out_tab_file)
        if file_exists and not overwrite:
            return (fs_fullid, True, "File already exists - skipped")

        create_subject_stats_table(
            fs_fullid,
            fs_subject_dir,
            out_tab_file=out_tab_file,
            add_bids_entities=is_bids,
            overwrite=overwrite,
        )
        return (fs_fullid, True, "Overwritten" if file_exists else None)

    except Exception as e:
        return (fs_fullid, False, f"{type(e).__name__}: {e}")


#####################################################################################################
def create_cohort_stats_table(
    out_folder: str | Path,
    ids_file: str | list[str] = None,
    fs_subject_dir: str | Path = None,
    max_workers: int = 1,
    overwrite: bool = False,
):
    """
    Create FreeSurfer stats tables for multiple subjects in parallel.

    One table is written per subject, following the folder layout described
    in :func:`process_subject`.

    Parameters
    ----------
    out_folder : str or Path
        The output folder for stats tables.

    ids_file : str or list of str, optional
        A text file containing subject IDs (one per line) or a list of subject
        IDs. If None, every folder starting with 'sub-' in the subjects
        directory is processed.

    fs_subject_dir : str or Path, optional
        The FreeSurfer subjects directory. If None, the SUBJECTS_DIR
        environment variable is used.

    max_workers : int, optional
        The maximum number of worker threads to use for parallel processing.
        Default is 1 (non-parallel).

    overwrite : bool, optional
        If False (default), subjects whose table already exists are skipped.
        If True, their tables are recomputed and overwritten.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If no subjects directory is available or it does not exist.

    Notes
    -----
    This function processes each subject in parallel using ThreadPoolExecutor
    and displays a progress bar. Errors are handled per subject, and a summary
    of created, overwritten, skipped and failed subjects is printed at the end.

    Example
    -------
    >>> create_cohort_stats_table(
    ...     "/path/to/output",
    ...     "/path/to/ids.txt",
    ...     "/path/to/freesurfer/subjects",
    ...     max_workers=4,
    ...     overwrite=True,
    ... )
    """
    out_folder = str(out_folder)

    if fs_subject_dir is None:
        fs_subject_dir = os.environ.get("SUBJECTS_DIR")
        if fs_subject_dir is None:
            raise ValueError(
                "Pass fs_subject_dir or set the SUBJECTS_DIR environment variable."
            )
    fs_subject_dir = str(fs_subject_dir)

    # Check that the folder exists
    if not os.path.isdir(fs_subject_dir):
        raise ValueError(
            f"The FreeSurfer subjects directory '{fs_subject_dir}' does not exist."
        )

    if ids_file is None:
        subject_ids = sorted(
            subj_dir
            for subj_dir in os.listdir(fs_subject_dir)
            if subj_dir.startswith("sub-")
            and os.path.isdir(os.path.join(fs_subject_dir, subj_dir))
        )
    else:
        # Imported here to avoid a circular import (pipelinetools imports freesurfertools)
        from . import pipelinetools as cltpipe

        # Use cltpipe.get_fullids2process to handle both list and file input
        subject_ids = cltpipe.get_fullids2process(ids_file)

    # Initialize console and display summary
    console = Console()
    console.print(
        Panel.fit(
            f"[bold green]FreeSurfer Stats Processing (Parallel)[/bold green]\n"
            f"[blue]Total subjects to process: {len(subject_ids)}[/blue]\n"
            f"[blue]Max workers: {max_workers}[/blue]\n"
            f"[blue]Overwrite existing tables: {overwrite}[/blue]",
            style="cyan",
        )
    )

    # Configure progress bar with custom columns
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(complete_style="green", finished_style="bright_green"),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        refresh_per_second=10,
    )

    # Process subjects with ThreadPoolExecutor and progress bar
    created_subjects = []
    overwritten_subjects = []
    skipped_subjects = []
    failed_subjects = []

    with progress:
        task = progress.add_task("Processing subjects", total=len(subject_ids))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_subject = {
                executor.submit(
                    process_subject, fs_fullid, fs_subject_dir, out_folder, overwrite
                ): fs_fullid
                for fs_fullid in subject_ids
            }

            # Process completed tasks as they finish
            for future in as_completed(future_to_subject):
                subject_id = future_to_subject[future]
                try:
                    subject_id, success, message = future.result()

                    if not success:
                        failed_subjects.append((subject_id, message))
                        progress.update(
                            task, description=f"Failed: [red]{subject_id}[/red]"
                        )
                        console.print(
                            f"[red]Error processing {subject_id}: {message}[/red]"
                        )

                    elif message == "Overwritten":
                        overwritten_subjects.append(subject_id)
                        progress.update(
                            task,
                            description=f"Overwritten: [green]{subject_id}[/green]",
                        )

                    elif message:
                        skipped_subjects.append(subject_id)
                        progress.update(
                            task,
                            description=f"Skipped: [yellow]{subject_id}[/yellow] ({message})",
                        )

                    else:
                        created_subjects.append(subject_id)
                        progress.update(
                            task, description=f"Completed: [green]{subject_id}[/green]"
                        )

                except Exception as exc:
                    failed_subjects.append((subject_id, str(exc)))
                    progress.update(
                        task, description=f"Failed: [red]{subject_id}[/red]"
                    )
                    console.print(
                        f"[red]Exception processing {subject_id}: {exc}[/red]"
                    )

                # Advance progress
                progress.advance(task)

    # Display final summary
    console.print(
        Panel.fit(
            f"[bold green]✓ Processing Complete![/bold green]\n"
            f"[green]Created: {len(created_subjects)}[/green]\n"
            f"[green]Overwritten: {len(overwritten_subjects)}[/green]\n"
            f"[yellow]Skipped (already existed): {len(skipped_subjects)}[/yellow]\n"
            f"[red]Failed: {len(failed_subjects)}[/red]",
            style="green",
        )
    )

    # Display failed subjects if any
    if failed_subjects:
        console.print("\n[bold red]Failed Subjects:[/bold red]")
        for subj_id, error in failed_subjects:
            console.print(f"  [red]• {subj_id}: {error}[/red]")


#####################################################################################################
def is_fs_output(folder: str | Path) -> bool:
    """
    Check if a folder is the output folder of a FreeSurfer subject.

    A subjects directory usually has other folders besides the subjects
    (templates such as ``fsaverage``, reports, logs). The folder of a subject
    is recognized by the folders that ``recon-all`` creates (``mri``, ``surf``,
    ``label`` and ``scripts``) and by its first input image,
    ``mri/orig/001.mgz``, which the templates do not have.

    Parameters
    ----------
    folder : str or Path
        Folder to check, for example ``<subjs_dir>/<subj_id>``.

    Returns
    -------
    bool
        True if the folder has the folders and the input image of a
        FreeSurfer subject.

    Notes
    -----
    Only the structure of the folder is checked, not how far the processing
    went: a subject that was only imported (``recon-all -i``) is a FreeSurfer
    output folder. See :meth:`FreeSurferSubject.get_proc_status` for the
    processing status.

    Examples
    --------
    >>> is_fs_output('/opt/freesurfer/subjects/bert')
    True
    >>> is_fs_output('/opt/freesurfer/subjects/fsaverage')
    False
    """
    folder = str(folder)
    if not os.path.isdir(folder):
        return False

    if not all(
        os.path.isdir(os.path.join(folder, name))
        for name in ("mri", "surf", "label", "scripts")
    ):
        return False

    return os.path.isfile(os.path.join(folder, "mri", "orig", "001.mgz"))


#####################################################################################################
def generate_cohort_qc_webpage(
    subjs_dir: str | Path = None,
    fs_ids: str | list[str] | Path = None,
    out_dir: str | Path = None,
    generate_reports: bool = False,
    overwrite: bool = False,
    max_workers: int = 1,
    outlier_threshold: float = 4.0,
    min_subjects: int = 20,
    **report_kwargs,
) -> str:
    """
    Generate the index web page of the quality control reports of a cohort.

    Creates a web page with one row per subject of the FreeSurfer subjects
    directory: processing status, holes and defects of the surfaces before
    the topology correction, estimated intracranial volume,
    mean cortical thickness, the rating of the subject and a link to its
    individual report (see :meth:`FreeSurferSubject.generate_qc_webpage`).
    The table can be sorted by any column. A box for each status and each
    rating shows any combination of them, the rows can also be filtered by
    name and left out one by one, and the identifiers of the rows shown and
    ticked can be downloaded as a text file, which ``fs_ids`` accepts::

        <out_dir>/
            index.html
            subjects.js
            metadata/   cohort_qc.tsv, cohort_qc.json, cohort_outliers.tsv,
                        cohort_ratings.tsv

    The index also flags the regional measures of each subject that are far
    from the ones of the cohort (see Notes).

    Parameters
    ----------
    subjs_dir : str or Path, optional
        FreeSurfer subjects directory. If None, uses the SUBJECTS_DIR
        environment variable. Default is None.

    fs_ids : str, list of str or Path, optional
        Subjects to include: one identifier, a list of identifiers or a text
        file with one identifier per line (such as the one downloaded from the
        index). If None, all the folders of ``subjs_dir`` are considered. In
        both cases only the FreeSurfer output folders are subjects of the
        cohort (see :func:`is_fs_output`). The other ones, such as the
        ``fsaverage`` templates, are listed at the end of the table with the
        status "not-freesurfer", without measures or report, so they can be
        filtered and their identifiers downloaded. Default is None.

    out_dir : str or Path, optional
        Folder of the index. If None, uses ``<subjs_dir>/qcqa``. Default is None.

    generate_reports : bool, optional
        If True, generates the individual report of the subjects that do not
        have one. Default is False.

    overwrite : bool, optional
        If True (with ``generate_reports``), generates again the individual
        reports that already exist. Default is False.

    max_workers : int, optional
        Number of individual reports generated at the same time, each one in
        its own process. Default is 1.

    outlier_threshold : float, optional
        Distance to the median of the cohort, in robust standard deviations,
        from which a regional measure is flagged as an outlier. Default is 4.0.

    min_subjects : int, optional
        Minimum number of subjects with a morphometry table needed to look
        for outliers. Default is 20.

    **report_kwargs
        Options for :meth:`FreeSurferSubject.generate_qc_webpage` (``n_slices``,
        ``overlay_alpha``, ``lut_file``, ``dpi``, ``surf_views``, ``stats_table``).

    Returns
    -------
    html_file : str
        Path to the generated ``index.html``.

    Raises
    ------
    ValueError
        If the subjects directory is not given and SUBJECTS_DIR is not set.

    FileNotFoundError
        If the subjects directory does not exist, or if ``fs_ids`` is a Path
        of a file that does not exist.

    Warns
    -----
    UserWarning
        If some of the identifiers of ``fs_ids`` are not FreeSurfer output
        folders of ``subjs_dir``. They are listed in the index with the status
        "not-freesurfer".

    Notes
    -----
    The measures are read from the files of each subject (``recon-all.log``,
    ``aseg.stats`` and the ``?h.thickness`` maps), so they are shown even for
    the subjects without an individual report. The mean cortical thickness is
    computed from the vertex-wise maps, over the vertices of the cortex label.

    The rating of a subject is read from the file downloaded with the rating
    widget of its report, when it is saved as
    ``<subj_id>/qcqa/metadata/<subj_id>_qc_rating.json``. The ratings of all
    the subjects are exported to ``metadata/cohort_ratings.tsv``, with one row
    for the subject and one for each rated or commented figure.

    ``subjects.js`` lists the reports of the cohort. The individual reports
    read it to show the links to the previous and next subject and to the
    index, which works when the index is in its default folder
    (``<subjs_dir>/qcqa``).

    A subject whose report cannot be generated (for example, without
    ``T1.mgz``) stays in the table without a link.

    The outliers are looked for in the morphometry tables that the individual
    reports save (``<subj_id>/qcqa/metadata/<subj_id>_stats_table.csv``), so
    only the subjects with a report generated with ``stats_table=True`` are
    compared. The measures compared are the mean thickness and the white
    surface area of the lobes and of the regions of the Desikan-Killiany
    atlas, and the volumes of the aseg (about 180 measures per subject). The
    distance of each value to the median of the cohort is expressed in robust
    standard deviations (1.4826 times the median absolute deviation). With
    this many measures some flags are expected by chance, more in small
    cohorts because their statistics are less stable: with the default
    threshold, about one flag every two subjects in a cohort of 20 normal
    subjects and one every 25 subjects in a cohort of 100. The volumes and
    areas also depend on the size of the head. The flags tell where to look,
    they are not a verdict.

    Examples
    --------
    >>> # Index of the reports that already exist
    >>> html_file = generate_cohort_qc_webpage('/data/freesurfer')
    >>>
    >>> # Generate the missing reports first, with 5 slices per orientation
    >>> html_file = generate_cohort_qc_webpage(
    ...     '/data/freesurfer', generate_reports=True, n_slices=5
    ... )
    """

    if subjs_dir is None:
        subjs_dir = os.environ.get("SUBJECTS_DIR")
        if not subjs_dir:
            raise ValueError(
                "The subjects directory must be passed as subjs_dir or set in "
                "the SUBJECTS_DIR environment variable."
            )
    subjs_dir = os.path.abspath(str(subjs_dir))
    if not os.path.isdir(subjs_dir):
        raise FileNotFoundError(f"The subjects directory does not exist: {subjs_dir}")

    out_dir = os.path.join(subjs_dir, "qcqa") if out_dir is None else str(out_dir)

    # Subjects of the cohort: the requested ones, or all the folders. The folders
    # that are not FreeSurfer output folders are listed apart
    if fs_ids is None:
        # Without the hidden folders and the folders of the index itself
        own = {os.path.abspath(out_dir), os.path.join(subjs_dir, "qcqa")}
        folders = sorted(
            name
            for name in os.listdir(subjs_dir)
            if os.path.isdir(os.path.join(subjs_dir, name))
            and not name.startswith(".")
            and os.path.join(subjs_dir, name) not in own
        )
        subj_ids = [s for s in folders if is_fs_output(os.path.join(subjs_dir, s))]
        skipped = [s for s in folders if s not in subj_ids]
    else:
        if isinstance(fs_ids, Path) and not fs_ids.is_file():
            raise FileNotFoundError(f"The file of subjects does not exist: {fs_ids}")
        if isinstance(fs_ids, (str, Path)) and os.path.isfile(fs_ids):
            with open(fs_ids) as f:
                requested = [line.strip() for line in f if line.strip()]
        elif isinstance(fs_ids, (str, Path)):
            requested = [str(fs_ids)]
        else:
            requested = [str(s) for s in fs_ids]

        requested = list(dict.fromkeys(requested))  # without repetitions
        subj_ids = [s for s in requested if is_fs_output(os.path.join(subjs_dir, s))]
        skipped = [s for s in requested if s not in subj_ids]
        if skipped:
            warnings.warn(
                f"{len(skipped)} of the requested subjects are not FreeSurfer output "
                f"folders of {subjs_dir} and are left out: {', '.join(skipped)}",
                stacklevel=2,
            )

    meta_dir = os.path.join(out_dir, "metadata")
    os.makedirs(meta_dir, exist_ok=True)

    # Individual reports to generate
    notes = {}
    if generate_reports:
        pending = [
            subj_id
            for subj_id in subj_ids
            if overwrite
            or not os.path.isfile(
                os.path.join(subjs_dir, subj_id, "qcqa", "index.html")
            )
        ]
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            transient=True,
            disable=not pending,
        ) as progress:
            task = progress.add_task("Quality control reports", total=len(pending))
            if max_workers > 1 and len(pending) > 1:
                # Separate processes: the 3D rendering is not safe in threads. They
                # are started clean (spawn) so they do not inherit a renderer
                with ProcessPoolExecutor(
                    max_workers=min(max_workers, len(pending)),
                    mp_context=multiprocessing.get_context("spawn"),
                ) as executor:
                    futures = {
                        executor.submit(
                            _generate_subject_qc_webpage,
                            subj_id,
                            subjs_dir,
                            report_kwargs,
                        ): subj_id
                        for subj_id in pending
                    }
                    for future in as_completed(futures):
                        notes[futures[future]] = future.result()
                        progress.advance(task)
            else:
                for subj_id in pending:
                    progress.update(
                        task, description=f"Quality control report of {subj_id}"
                    )
                    notes[subj_id] = _generate_subject_qc_webpage(
                        subj_id, subjs_dir, report_kwargs
                    )
                    progress.advance(task)

    rows = []
    ratings = []
    for subj_id in subj_ids:
        subj_dir = os.path.join(subjs_dir, subj_id)
        subject = FreeSurferSubject(subj_id, subjs_dir)
        subject.get_proc_status()

        report = os.path.join(subj_dir, "qcqa", "index.html")
        row = fsutils.qc_cohort_row(subject, report if os.path.isfile(report) else None)
        if row["report"]:
            row["report"] = os.path.relpath(row["report"], out_dir).replace(os.sep, "/")
        row["note"] = notes.get(subj_id)
        rows.append(row)
        ratings += fsutils.qc_rating_rows(subj_id, fsutils.qc_read_rating(subj_dir))

    # Folders that are not FreeSurfer output folders: listed without measures
    for name in skipped:
        exists = os.path.isdir(os.path.join(subjs_dir, name))
        rows.append(
            fsutils.qc_cohort_other_row(
                name,
                (
                    "Not a FreeSurfer output folder"
                    if exists
                    else "The folder does not exist"
                ),
            )
        )

    # Ratings of all the subjects in a single table
    ratings_file = os.path.join(meta_dir, "cohort_ratings.tsv")
    if ratings:
        pd.DataFrame(ratings).to_csv(ratings_file, sep="\t", index=False)
    elif os.path.isfile(ratings_file):
        os.remove(ratings_file)

    # List of the reports, for the links to the previous and next subject of the
    # individual reports
    with open(os.path.join(out_dir, "subjects.js"), "w", encoding="utf-8") as f:
        f.write(
            "window.QC_COHORT = "
            + json.dumps(
                {
                    "subjects": [
                        {"id": r["subject_id"], "report": r["report"]}
                        for r in rows
                        if r["report"]
                    ]
                }
            )
            + ";\n"
        )

    # Regional measures far from the ones of the cohort
    tables = {}
    for row in rows:
        table_file = os.path.join(
            subjs_dir,
            row["subject_id"],
            "qcqa",
            "metadata",
            f"{row['subject_id']}_stats_table.csv",
        )
        if os.path.isfile(table_file):
            tables[row["subject_id"]] = fsutils.qc_clean_stats_table(
                pd.read_csv(table_file, sep=None, engine="python")
            )
    outliers = fsutils.qc_cohort_outliers(
        tables, threshold=outlier_threshold, min_subjects=min_subjects
    )
    for row in rows:
        row["outliers"] = None
        if outliers is not None and row["subject_id"] in tables:
            row["outliers"] = int((outliers["subject_id"] == row["subject_id"]).sum())
    outliers_file = os.path.join(meta_dir, "cohort_outliers.tsv")
    if outliers is not None:
        outliers.to_csv(outliers_file, sep="\t", index=False)
    elif os.path.isfile(outliers_file):
        os.remove(outliers_file)
    outlier_info = {
        "threshold": outlier_threshold,
        "min_subjects": min_subjects,
        "n_tables": len(tables),
    }

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    table = pd.DataFrame(rows)
    if rows:
        # Keep the counts as integers in the subjects without values
        counts = ["holes", "defects", "outliers"]
        table[counts] = table[counts].astype("Int64")
    table.to_csv(os.path.join(meta_dir, "cohort_qc.tsv"), sep="\t", index=False)
    with open(os.path.join(meta_dir, "cohort_qc.json"), "w") as f:
        json.dump(
            {
                "subjects_dir": subjs_dir,
                "generated": generated,
                "skipped": skipped,
                "subjects": rows,
            },
            f,
            indent=2,
        )

    html_file = os.path.join(out_dir, "index.html")
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(
            fsutils.qc_build_cohort_html(
                rows,
                subjs_dir,
                generated,
                outliers,
                outlier_info,
                bool(ratings),
            )
        )

    return html_file


def _generate_subject_qc_webpage(
    subj_id: str, subjs_dir: str, report_kwargs: dict
) -> str | None:
    """
    Generate the quality control report of a subject of a cohort.

    Returns None, or the reason why the report could not be generated. It is a
    function of the module so that it can run in another process.
    """
    try:
        FreeSurferSubject(subj_id, subjs_dir).generate_qc_webpage(**report_kwargs)
    except FileNotFoundError as e:
        return str(e)
    return None


#####################################################################################################
def create_fsaverage_links(
    fssubj_dir: str | Path,
    fsavg_dir: str | Path = None,
    refsubj_name: str = None,
):
    """
    Create symbolic links to the fsaverage reference subject folder.

    Creates symbolic links from a custom FreeSurfer subjects directory to the
    standard fsaverage template, enabling FreeSurfer tools to locate reference data.

    Parameters
    ----------
    fssubj_dir : str or Path
        Target FreeSurfer subjects directory where the link will be created.

    fsavg_dir : str or Path, optional
        Source fsaverage directory path. If None, uses FREESURFER_HOME/subjects/fsaverage.
        Default is None.

    refsubj_name : str, optional
        Reference subject name. If None, uses 'fsaverage'. Default is None.

    Returns
    -------
    link_folder : str
        Path to the created symbolic link.

    Raises
    ------
    ValueError
        If the FreeSurfer subjects directory or fsaverage directory doesn't exist.

    Examples
    --------
    >>> # Create standard fsaverage link
    >>> link_path = create_fsaverage_links('/data/freesurfer_subjects')
    >>>
    >>> # Create link with custom reference
    >>> link_path = create_fsaverage_links(
    ...     '/data/freesurfer_subjects',
    ...     refsubj_name='fsaverage6'
    ... )
    """

    if isinstance(fssubj_dir, Path):
        fssubj_dir = str(fssubj_dir)

    if fsavg_dir is not None:
        if isinstance(fsavg_dir, Path):
            fsavg_dir = str(fsavg_dir)

    if refsubj_name is None:
        refsubj_name = "fsaverage"

    # Verify if the FreeSurfer directory exists
    if not os.path.isdir(fssubj_dir):
        raise ValueError("The selected FreeSurfer directory does not exist")

    # Create the link to the fsaverage folder
    link_folder = os.path.join(fssubj_dir, refsubj_name)

    # If the link_folder already exists and is a link, return it
    if os.path.islink(link_folder):
        return link_folder

    elif os.path.isdir(link_folder):
        return link_folder
    elif os.path.isfile(link_folder):
        raise ValueError(
            f"The path {link_folder} already exists and is not a directory"
        )

    else:

        # Creating and verifying the freesurfer directory for the reference name
        if fsavg_dir is None:
            if refsubj_name is None:
                fsavg_dir = os.path.join(
                    os.environ["FREESURFER_HOME"], "subjects", "fsaverage"
                )
            else:
                fsavg_dir = os.path.join(
                    os.environ["FREESURFER_HOME"], "subjects", refsubj_name
                )
        else:
            if fsavg_dir.endswith(os.path.sep):
                fsavg_dir = fsavg_dir[0:-1]

            if refsubj_name is not None:
                if not fsavg_dir.endswith(refsubj_name):
                    fsavg_dir = os.path.join(fsavg_dir, refsubj_name)

        if not os.path.isdir(fsavg_dir):
            raise ValueError("The selected fsaverage directory does not exist")

        # Taking into account that the fsaverage folder could not be named fsaverage
        refsubj_name = os.path.basename(fsavg_dir)

        if not os.path.exists(link_folder):  # Changed from os.path.isdir
            try:
                if sys.platform.startswith("win"):
                    # Windows implementation. os.symlink avoids shelling out to
                    # cmd.exe's "mklink" builtin, which needs shell=True and
                    # mangles paths containing spaces.
                    os.symlink(fsavg_dir, link_folder, target_is_directory=True)
                else:
                    # Unix/Linux implementation
                    subprocess.run(
                        [
                            "ln",
                            "-s",
                            fsavg_dir,
                            link_folder,
                        ],  # Fixed: specify exact target
                        check=True,
                        capture_output=True,
                        text=True,
                    )
            except subprocess.CalledProcessError as e:
                raise ValueError(f"Failed to create symbolic link: {e}") from e

    return link_folder


####################################################################################################
def remove_fsaverage_links(linkavg_folder: str | Path):
    """
    Remove symbolic links to the fsaverage folder.

    Safely removes symbolic links to fsaverage directories that don't point
    to the original FreeSurfer installation location.

    Parameters
    ----------
    linkavg_folder : str or Path
        Path to the fsaverage link folder to potentially remove.

    Notes
    -----
    Only removes links that don't point to the original FREESURFER_HOME
    location to prevent accidental deletion of the actual fsaverage data.

    Examples
    --------
    >>> # Remove custom fsaverage link
    >>> remove_fsaverage_links('/data/freesurfer_subjects/fsaverage')
    """
    if isinstance(linkavg_folder, Path):
        linkavg_folder = str(linkavg_folder)

    # fsaverage of the FreeSurfer installation, if there is one
    fs_home = os.environ.get("FREESURFER_HOME")
    fssubj_dir_orig = (
        os.path.realpath(os.path.join(fs_home, "subjects", "fsaverage"))
        if fs_home
        else None
    )

    # if linkavg_folder is a link then remove it
    if (
        os.path.islink(linkavg_folder)
        and os.path.realpath(linkavg_folder) != fssubj_dir_orig
    ):
        os.remove(linkavg_folder)


####################################################################################################
def region_to_vertexwise(
    reg_values: np.ndarray, labels: np.ndarray, reg_ctable: np.ndarray
) -> np.ndarray:
    """
    Map regional values to vertex-wise values using parcellation labels.

    Assigns regional measurements to individual vertices based on their
    parcellation labels, creating vertex-wise data from region-wise data.

    Parameters
    ----------
    reg_values : np.ndarray
        Array of values for each region. Can be 1D or 2D array.

    labels : np.ndarray
        Array of parcellation labels for each vertex.

    reg_ctable : np.ndarray
        Color table with shape (N, 5) where column 4 contains region labels.

    Returns
    -------
    vertex_values : np.ndarray
        Array with values mapped to each vertex. Shape: (num_vertices, num_measures).

    Raises
    ------
    ValueError
        If number of regions in reg_values doesn't match reg_ctable dimensions
        or if reg_values has more than 2 dimensions.

    Examples
    --------
    >>> # Map thickness values to vertices
    >>> regional_thickness = np.array([2.5, 3.1, 2.8])
    >>> vertex_thickness = region_to_vertexwise(
    ...     regional_thickness, vertex_labels, color_table
    ... )
    """

    # check that the number of rows of reg_values matches the number of regions in reg_ctable
    if reg_values.shape[0] != reg_ctable.shape[0]:
        raise ValueError(
            "The number of rows in reg_values must match the number of regions in reg_ctable"
        )
    # Ensure reg_values is a 2D array
    if reg_values.ndim == 1:
        reg_values = reg_values.reshape(-1, 1)
    elif reg_values.ndim > 2:
        raise ValueError("reg_values must be a 1D or 2D array")

    n_cols = reg_values.shape[1]

    vertex_values = np.zeros(
        (len(labels), n_cols), dtype=np.float32
    )  # Default value is 0

    for i, region_info in enumerate(reg_ctable):
        # Find vertices with this label
        indices = np.where(labels == region_info[4])[0]

        # Assign the region color (RGB from first 3 columns)
        if len(indices) > 0:
            vertex_values[indices, :] = reg_values[i, :]

    return vertex_values


#####################################################################################################
def create_vertex_colors(labels: np.ndarray, reg_ctable: np.ndarray) -> np.ndarray:
    """
    Create per-vertex RGBA colors based on parcellation labels.

    Assigns colors to vertices based on their parcellation region using
    the color table information.

    Parameters
    ----------
    labels : np.ndarray
        Array of parcellation labels for each vertex.

    reg_ctable : np.ndarray
        Color table with shape (N, 5) where first 3 columns are RGB values
        and column 4 contains region labels.

    Returns
    -------
    vertex_colors : np.ndarray
        Array of colors for each vertex with shape (num_vertices, 4): the R, G, B
        and A columns of the color table. Unlabeled vertices are gray
        (240, 240, 240).

    Examples
    --------
    >>> # Create vertex colors for visualization
    >>> colors = create_vertex_colors(vertex_labels, color_table)
    >>> print(f"Colors shape: {colors.shape}")  # (num_vertices, 4)
    """

    # Automatically detect the range of the colors in reg_ctable
    if reg_ctable.shape[1] != 5:
        raise ValueError(
            "The color table must have 5 columns: R, G, B, A, and packed RGB value"
        )

    return cltcol.get_colors_from_colortable(labels, reg_ctable)


#####################################################################################################
def colors2colortable(colors: list | np.ndarray):
    """
    Convert color list to FreeSurfer color table format.

    Transforms hexadecimal colors or RGB arrays into FreeSurfer's standard
    color table format with packed RGB values.

    Parameters
    ----------
    colors : list or np.ndarray
        List of hexadecimal color strings (e.g., ['#FF0000', '#00FF00'])
        or numpy array of RGB values.

    Returns
    -------
    colortable : np.ndarray
        FreeSurfer color table with shape (N, 5) containing RGB values,
        alpha channel, and packed RGB values.

    Raises
    ------
    ValueError
        If colors is not a list or numpy array.

    Examples
    --------
    >>> # Convert hex colors to color table
    >>> hex_colors = ["#FF0000", "#00FF00", "#0000FF"]
    >>> ctab = colors2colortable(hex_colors)
    >>> print(f"Color table shape: {ctab.shape}")
    """

    colortable = cltcol.colors_to_table(colors)

    # Ensure the color table has 5 columns: R, G, B, A, packed RGB and they are integer type
    colortable = colortable.astype(np.uint32)

    return colortable


#####################################################################################################
def resolve_colortable_duplicates(color_table):
    """
    Make all RGB colors in FreeSurfer color table unique.

    Identifies duplicate RGB colors and modifies them by incrementing color
    channels until uniqueness is achieved. Updates packed RGB values accordingly.

    Parameters
    ----------
    color_table : np.ndarray
        FreeSurfer color table with shape (n, 5) where columns 0-2 are RGB,
        column 3 is alpha, and column 4 is packed RGB value.

    Returns
    -------
    modified_table : np.ndarray
        Updated color table with unique colors.

    modification_log : dict
        Dictionary containing details of changes made including original
        duplicates count and list of modifications.

    packed_values_mapping : dict
        Dictionary with 'old_values' and 'new_values' arrays for updating
        label maps accordingly.

    Examples
    --------
    >>> # Resolve duplicate colors
    >>> unique_table, log, mapping = resolve_colortable_duplicates(color_table)
    >>> print(f"Modified {len(log['modifications_made'])} colors")
    """

    # Create a copy to avoid modifying the original
    table = color_table.copy()

    # Track modifications
    modification_log = {
        "original_duplicates": 0,
        "modifications_made": [],
        "final_unique_colors": 0,
    }

    # Track old and new packed values for map correction
    old_packed_values = []
    new_packed_values = []

    # Find duplicates by grouping indices by RGB values
    rgb_to_indices = defaultdict(list)
    for i, row in enumerate(table):
        rgb_key = tuple(row[:3].astype(int))  # Ensure integers (R, G, B)
        rgb_to_indices[rgb_key].append(i)

    # Count original duplicates
    duplicate_groups = {
        rgb: indices for rgb, indices in rgb_to_indices.items() if len(indices) > 1
    }
    modification_log["original_duplicates"] = sum(
        len(indices) - 1 for indices in duplicate_groups.values()
    )

    # Process each duplicate group
    for rgb_key, indices in duplicate_groups.items():
        # Keep the first occurrence unchanged, modify the rest
        for table_idx in indices[1:]:
            original_rgb = table[table_idx][:3].copy().astype(int)

            # Store old packed value
            old_packed_value = int(table[table_idx][4])
            old_packed_values.append(old_packed_value)

            # Find a unique color by trying modifications
            new_rgb = find_unique_color(
                table[table_idx][:3].astype(int), rgb_to_indices
            )

            # Update the table
            table[table_idx][:3] = new_rgb

            # Recalculate packed RGB value: R + (G << 8) + (B << 16)
            packed_rgb = (
                int(new_rgb[0]) + (int(new_rgb[1]) << 8) + (int(new_rgb[2]) << 16)
            )
            table[table_idx][4] = packed_rgb

            # Store new packed value
            new_packed_values.append(packed_rgb)

            # Update our tracking dictionary
            new_rgb_key = tuple(new_rgb)
            rgb_to_indices[new_rgb_key] = [table_idx]
            rgb_to_indices[rgb_key].remove(table_idx)

            # Determine which channel was modified and by how much
            diff = new_rgb - original_rgb
            modified_channel_idx = np.nonzero(diff)[0][0]  # First non-zero difference
            channel_names = ["R", "G", "B"]

            # Log the modification
            modification_log["modifications_made"].append(
                {
                    "index": table_idx,
                    "original_rgb": original_rgb.tolist(),
                    "new_rgb": new_rgb.tolist(),
                    "channel_modified": channel_names[modified_channel_idx],
                    "increment_applied": int(diff[modified_channel_idx]),
                    "new_packed_value": packed_rgb,
                }
            )

    # Verify uniqueness
    final_rgb_values = [tuple(row[:3].astype(int)) for row in table]
    unique_colors = len(set(final_rgb_values))
    modification_log["final_unique_colors"] = unique_colors

    # Verify no negative values
    if np.any(table[:, :3] < 0):
        raise ValueError("Negative RGB values detected after processing!")

    # Verify no values exceed 255
    if np.any(table[:, :3] > 255):
        raise ValueError("RGB values exceeding 255 detected after processing!")

    # Create mapping dictionary for correcting maps
    packed_values_mapping = {
        "old_values": np.array(old_packed_values),
        "new_values": np.array(new_packed_values),
    }

    return table, modification_log, packed_values_mapping


######################################################################################################
def find_unique_color(rgb, rgb_to_indices):
    """
    Find unique RGB color by systematically modifying channels.

    Helper function that searches for an unused RGB color by incrementing
    or decrementing color channels in order: Blue, Green, Red.

    Parameters
    ----------
    rgb : np.ndarray
        Original RGB values [R, G, B].

    rgb_to_indices : dict
        Dictionary mapping RGB tuples to indices for collision detection.

    Returns
    -------
    np.ndarray
        New unique RGB values.

    Raises
    ------
    RuntimeError
        If no unique color can be found (extremely rare).
    """
    rgb = rgb.astype(int)

    # Try modifying channels in order: B, G, R (to minimize visual impact)
    for channel_idx in [2, 1, 0]:  # B, G, R

        # First, try positive increments (safer as they avoid negative values)
        for increment in range(1, 256):  # Try +1, +2, +3, ... up to +255
            new_rgb = rgb.copy()

            # Check if we can add this increment without exceeding 255
            if new_rgb[channel_idx] + increment <= 255:
                new_rgb[channel_idx] += increment
                new_rgb_key = tuple(new_rgb)

                # Check if this color is unique (not in the dictionary)
                if new_rgb_key not in rgb_to_indices:
                    return new_rgb

        # If positive increments don't work, try negative increments
        for decrement in range(1, 256):  # Try -1, -2, -3, ... up to -255
            new_rgb = rgb.copy()

            # Check if we can subtract this decrement without going below 0
            if new_rgb[channel_idx] - decrement >= 0:
                new_rgb[channel_idx] -= decrement
                new_rgb_key = tuple(new_rgb)

                # Check if this color is unique (not in the dictionary)
                if new_rgb_key not in rgb_to_indices:
                    return new_rgb

    # If we get here, we couldn't find a unique color by modifying single channels
    # This is extremely unlikely but let's try modifying two channels
    for channel1 in [0, 1, 2]:
        for channel2 in [0, 1, 2]:
            if channel1 != channel2:
                for inc1 in range(1, 10):  # Limit to small increments for two channels
                    for inc2 in range(1, 10):
                        new_rgb = rgb.copy()

                        if (
                            new_rgb[channel1] + inc1 <= 255
                            and new_rgb[channel2] + inc2 <= 255
                        ):
                            new_rgb[channel1] += inc1
                            new_rgb[channel2] += inc2
                            new_rgb_key = tuple(new_rgb)

                            if new_rgb_key not in rgb_to_indices:
                                return new_rgb

    # Last resort: this should never happen with proper color tables
    raise RuntimeError(
        f"Could not find unique color for RGB {rgb}. Color space might be saturated."
    )


#######################################################################################################
def verify_packed_rgb_values(color_table):
    """
    Verify that packed RGB values are correctly calculated.

    Checks if the packed RGB values (column 4) match the calculated values
    from RGB channels using the formula: R + (G << 8) + (B << 16).

    Parameters
    ----------
    color_table : np.ndarray
        FreeSurfer color table to verify.

    Returns
    -------
    all_correct : bool
        True if all packed values are correct.

    incorrect_indices : list
        List of dictionaries with details of incorrect entries.

    Examples
    --------
    >>> # Verify color table integrity
    >>> is_correct, errors = verify_packed_rgb_values(color_table)
    >>> if not is_correct:
    ...     print(f"Found {len(errors)} incorrect packed values")
    """

    all_correct = True
    incorrect_indices = []

    for i, row in enumerate(color_table):
        r, g, b = int(row[0]), int(row[1]), int(row[2])
        expected_packed = r + (g << 8) + (b << 16)
        actual_packed = int(row[4])

        if expected_packed != actual_packed:
            all_correct = False
            incorrect_indices.append(
                {
                    "index": i,
                    "rgb": [r, g, b],
                    "expected_packed": expected_packed,
                    "actual_packed": actual_packed,
                }
            )

    return all_correct, incorrect_indices


########################################################################################################
def detect_hemi(file_name: str | Path) -> str | None:
    """
    Detect hemisphere from filename using common naming conventions.

    Identifies left ('lh') or right ('rh') hemisphere from FreeSurfer and
    BIDS-style filenames using various naming patterns.

    Parameters
    ----------
    file_name : str or Path
        Filename to analyze for hemisphere information.

    Returns
    -------
    hemi : str or None
        Hemisphere identifier ('lh' or 'rh') or None if not detected.

    Notes
    -----
    Recognizes patterns like 'lh.', 'rh.', 'hemi-L', 'hemi-left', etc.
    Issues warning if hemisphere cannot be determined.

    Examples
    --------
    >>> # Detect from FreeSurfer filename
    >>> hemi = detect_hemi('lh.aparc.annot')
    >>> print(hemi)  # 'lh'
    >>>
    >>> # Detect from BIDS filename
    >>> hemi = detect_hemi('sub-01_hemi-L_pial.surf.gii')
    >>> print(hemi)  # 'lh'
    """

    if isinstance(file_name, Path):
        file_name = str(file_name)

    # Detecting the hemisphere
    surf_name = os.path.basename(file_name)
    file_name = surf_name.lower()

    # Find in the string annot_name if it is lh. or rh.
    if "lh." in surf_name:
        hemi = "lh"
    elif "rh." in surf_name:
        hemi = "rh"
    elif "hemi-" in surf_name:
        tmp_hemi = surf_name.split("-")[1].split("_")[0]
        tmp_ent = cltbids.str2entity(file_name)
        if "hemi" in tmp_ent.keys():
            tmp_hemi = tmp_ent["hemi"]

        if tmp_hemi in ["lh", "l", "left", "lefthemisphere"]:
            hemi = "lh"
        elif tmp_hemi in ["rh", "r", "right", "righthemisphere"]:
            hemi = "rh"
        else:
            hemi = None
            warnings.warn(
                "The hemisphere could not be extracted from the annot filename. Please provide it as an argument",
                stacklevel=2,
            )
    else:
        hemi = None
        warnings.warn(
            "The hemisphere could not be extracted from the annot filename. Please provide it as an argument",
            stacklevel=2,
        )

    return hemi


###########################################################################################################
def parse_freesurfer_lta(filepath: str | Path) -> dict:
    """
    Parse a FreeSurfer .lta (Linear Transform Array) file.

    Parameters:
    -----------
    filepath : str or Path
        Path to the .lta file

    Returns:
    --------
    dict
        Dictionary containing parsed information including cras coordinates
    """

    def parse_cras_line(line: str) -> tuple[float, float, float]:
        """Parse a cras line and return x, y, z coordinates"""
        # Split by '=' and take the right side, then split by whitespace
        coords_str = line.split("=")[1].strip()
        coords = [float(x) for x in coords_str.split()]
        return tuple(coords)

    def parse_matrix_section(lines: list, start_idx: int) -> np.ndarray:
        """Parse the 4x4 transformation matrix"""
        matrix = []
        for i in range(4):
            row = [float(x) for x in lines[start_idx + i].strip().split()]
            matrix.append(row)
        return np.array(matrix)

    result = {
        "src_cras": None,
        "dst_cras": None,
        "transform_matrix": None,
        "src_volume_info": {},
        "dst_volume_info": {},
    }
    if isinstance(filepath, Path):
        filepath = str(filepath)

    with open(filepath) as file:
        lines = file.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Parse transformation matrix
        if line.startswith("1 4 4"):
            result["transform_matrix"] = parse_matrix_section(lines, i + 1)
            i += 5  # Skip matrix lines
            continue

        # Parse source volume info
        elif line == "src volume info":
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("dst volume info"):
                src_line = lines[i].strip()
                if src_line.startswith("cras"):
                    result["src_cras"] = parse_cras_line(src_line)
                elif src_line.startswith("filename"):
                    result["src_volume_info"]["filename"] = src_line.split("=")[
                        1
                    ].strip()
                elif src_line.startswith("volume"):
                    vol_dims = [int(x) for x in src_line.split("=")[1].strip().split()]
                    result["src_volume_info"]["volume"] = vol_dims
                i += 1
            continue

        # Parse destination volume info
        elif line == "dst volume info":
            i += 1
            while i < len(lines) and lines[i].strip():
                dst_line = lines[i].strip()
                if dst_line.startswith("cras"):
                    result["dst_cras"] = parse_cras_line(dst_line)
                elif dst_line.startswith("filename"):
                    result["dst_volume_info"]["filename"] = dst_line.split("=")[
                        1
                    ].strip()
                elif dst_line.startswith("volume"):
                    vol_dims = [int(x) for x in dst_line.split("=")[1].strip().split()]
                    result["dst_volume_info"]["volume"] = vol_dims
                i += 1
            continue

        i += 1

    return result


#########################################################################################################
def get_cras_coordinates(
    filepath: str | Path, source: bool = True
) -> tuple[float, float, float]:
    """
    Simple function to extract just the cras coordinates.

    Parameters:
    -----------
    filepath : str or Path
        Path to the .lta file
    source : bool
        If True, return source cras; if False, return destination cras

    Returns:
    --------
    tuple
        (x, y, z) coordinates
    """
    parsed_data = parse_freesurfer_lta(filepath)

    if source:
        return parsed_data["src_cras"]
    else:
        return parsed_data["dst_cras"]


############################################################################################################
def load_lobes_json(lobes_json: str | Path = None):
    """
    Load JSON file containing anatomical lobe definitions.

    Loads configuration file that defines how brain regions are grouped
    into anatomical lobes for coarser-grained analyses.

    Parameters
    ----------
    lobes_json : str, Path, optional
        Path to custom JSON file. If None, uses default configuration
        file included with the package. Default is None.

    Returns
    -------
    pipe_dict : dict
        Dictionary containing lobe definitions and grouping schemes.

    Raises
    ------
    ValueError
        If the specified JSON file doesn't exist.

    Examples
    --------
    >>> # Load default lobe definitions
    >>> lobes_config = load_lobes_json()
    >>> print(lobes_config.keys())
    >>>
    >>> # Load custom definitions
    >>> custom_config = load_lobes_json('/path/to/custom_lobes.json')
    """

    # Get the absolute of this file
    if lobes_json is None:
        cwd = os.path.dirname(os.path.abspath(__file__))
        lobes_json = os.path.join(cwd, "config", "lobes.json")
    else:
        if isinstance(lobes_json, Path):
            lobes_json = str(lobes_json)

        if not os.path.isfile(lobes_json):
            raise ValueError(
                "Please, provide a valid JSON file containing the lobes definition dictionary."
            )

    with open(lobes_json, encoding="utf-8") as f:
        pipe_dict = json.load(f)

    return pipe_dict


############################################################################################################
def get_version(cont_tech: str = "local", cont_image: str | Path = None):
    """
    Get FreeSurfer version number from installation or container.

    Queries FreeSurfer installation to determine version number, supporting
    both local installations and containerized environments.

    Parameters
    ----------
    cont_tech : str, optional
        Container technology: 'local', 'docker', 'singularity'. Default is 'local'.

    cont_image : str or Path, optional
        Container image specification when using containerization. Default is None.

    Returns
    -------
    vers_cad : str or None
        FreeSurfer version number (e.g., '7.2.0'), or None if the version could not
        be determined (e.g. for development builds).

    Examples
    --------
    >>> # Get local FreeSurfer version
    >>> version = get_version()
    >>> print(f"FreeSurfer version: {version}")
    >>>
    >>> # Get version from Docker container
    >>> version = get_version(
    ...     cont_tech='docker',
    ...     cont_image='freesurfer/freesurfer:7.2.0'
    ... )
    """

    # Running the version command
    cmd_bashargs = ["recon-all", "-version"]
    cmd_cont = cltmisc.generate_container_command(
        cmd_bashargs, cont_tech, cont_image
    )  # Generating container command
    out_cmd = subprocess.run(cmd_cont, stdout=subprocess.PIPE, text=True)

    for st_ver in out_cmd.stdout.split("-"):
        version = re.search(r"\d+(?:\.\d+)+", st_ver)
        if version:
            return version.group(0)

    return None


############################################################################################################
def _version_tuple(version: str | None) -> tuple | None:
    """Convert a version such as '7.4.1' to (7, 4, 1), or None if it is unknown."""
    if not version:
        return None
    numbers = [int(n) for n in re.findall(r"\d+", str(version))[:3]]
    return tuple(numbers) if numbers else None
