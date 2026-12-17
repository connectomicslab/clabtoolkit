"""Tests for the visualizationtools module.

Only the parts that do not need a display or a plotting backend are tested: the
configuration, themes, view and layout lookup, titles, colors and the dispatch of the
objects to the plotter. The PyVista plotter is replaced by a fake that records the calls.
plot, plot_hemispheres, plot_scene, the colorbar rendering and create_carpet_plot are
not covered here.
"""

import json
import warnings

import nibabel as nib
import numpy as np
import pytest

import clabtoolkit.parcellationtools as cltparc
import clabtoolkit.pointstools as cltpts
import clabtoolkit.surfacetools as cltsurf
import clabtoolkit.tracttools as clttract
import clabtoolkit.visualization_utils as visutils
import clabtoolkit.visualizationtools as cltvis
import clabtoolkit.volumetools as cltvol

ALL_LAYOUTS = [
    "8_views",
    "8_views_8x1",
    "8_views_1x8",
    "6_views",
    "6_views_6x1",
    "6_views_1x6",
    "4_views",
    "4_views_4x1",
    "4_views_1x4",
    "2_views",
]
SINGLE_VIEWS = ["lateral", "medial", "dorsal", "ventral", "rostral", "caudal"]


class FakeCamera:
    def __init__(self):
        self.azimuth = 0
        self.elevation = 0
        self.zoom_factor = None

    def zoom(self, factor):
        self.zoom_factor = factor


class FakePlotter:
    """Records what the BrainPlotter sends to a pyvista.Plotter."""

    def __init__(self):
        self.calls = []
        self.camera = FakeCamera()
        self.camera_position = None

    def add_mesh(self, *args, **kwargs):
        self.calls.append(("mesh", args, kwargs))

    def add_points(self, *args, **kwargs):
        self.calls.append(("points", args, kwargs))

    def subplot(self, *args):
        self.calls.append(("subplot", args, {}))


@pytest.fixture
def plotter():
    return cltvis.BrainPlotter()


@pytest.fixture
def fake():
    return FakePlotter()


@pytest.fixture
def saved_plotter(tmp_path):
    """BrainPlotter whose configuration lives in a temporary file."""
    config = tmp_path / "viz_config.json"
    cltvis.BrainPlotter().save_config(config)
    return cltvis.BrainPlotter(config), config


@pytest.fixture
def surface():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    surf = cltsurf.Surface(vertices=vertices, faces=faces, color="#ff0000", name="t")
    surf.mesh.point_data["rgba"] = np.tile([1.0, 0.0, 0.0, 1.0], (4, 1))
    return surf


######################################################################################################
class TestInit:
    def test_default_configuration(self, plotter):
        for section in (
            "figure_conf",
            "views_conf",
            "layouts_conf",
            "objs_conf",
            "themes_conf",
        ):
            assert isinstance(getattr(plotter, section), dict)
        assert plotter.config_file.endswith("viz_views.json")

    def test_configuration_from_dict_overrides_defaults(self):
        plot = cltvis.BrainPlotter({"figure_conf": {"title_font_size": 20}})
        assert plot.figure_conf["title_font_size"] == 20
        assert "background_color" in plot.figure_conf  # the other defaults are kept

    def test_input_dict_is_not_modified(self):
        conf = {"figure_conf": {"title_font_size": 20}}
        cltvis.BrainPlotter(conf)
        assert conf == {"figure_conf": {"title_font_size": 20}}

    def test_configuration_from_file(self, saved_plotter):
        plot, config = saved_plotter
        assert str(plot.config_file) == str(config)

    def test_invalid_configuration_is_reported_and_defaults_are_used(self, capsys):
        plot = cltvis.BrainPlotter(5)
        assert "Error loading configuration file" in capsys.readouterr().out
        assert plot.figure_conf["title_font_size"] == 11

    def test_missing_configuration_file_is_reported(self, tmp_path, capsys):
        cltvis.BrainPlotter(tmp_path / "missing.json")
        assert "Error loading configuration file" in capsys.readouterr().out

    def test_instances_do_not_share_configuration(self):
        a, b = cltvis.BrainPlotter(), cltvis.BrainPlotter()
        a.update_figure_config(title_font_size=20)
        assert b.figure_conf["title_font_size"] == 11

    def test_update_configs_merges_known_sections(self, plotter, capsys):
        plotter._update_configs(
            {"figure_conf": {"title_font_size": 7}, "unknown_section": {}}
        )
        assert plotter.figure_conf["title_font_size"] == 7
        assert "unknown_section" in capsys.readouterr().out


######################################################################################################
class TestViewsAndLayouts:
    def test_view_names(self, plotter, capsys):
        assert plotter.list_available_view_names() == [
            "Lateral",
            "Medial",
            "Dorsal",
            "Ventral",
            "Rostral",
            "Caudal",
        ]
        assert "Lateral" in capsys.readouterr().out

    def test_layouts(self, plotter, capsys):
        layouts = plotter.list_available_layouts()
        assert list(layouts) == ALL_LAYOUTS
        assert layouts["8_views"]["shape"] == [2, 4]
        assert layouts["8_views"]["num_views"] == 8
        assert len(layouts["8_views"]["views"]) == 8
        assert "Available Brain Visualization Layouts" in capsys.readouterr().out

    def test_layout_details(self, plotter, capsys):
        details = plotter.get_layout_details("4_views")
        assert details["shape"] == [2, 2]
        assert details["views"] == [
            "lh-lateral",
            "rh-lateral",
            "lh-medial",
            "rh-medial",
        ]

    def test_unknown_layout_details(self, plotter, capsys):
        assert plotter.get_layout_details("nope") is None

    def test_multiview_layouts(self, plotter):
        assert plotter._list_multiviews_layouts() == ALL_LAYOUTS

    def test_single_views(self, plotter):
        assert plotter._list_single_views() == SINGLE_VIEWS

    def test_all_views_and_layouts(self, plotter):
        assert plotter._list_all_views_and_layouts() == ALL_LAYOUTS + SINGLE_VIEWS

    def test_valid_views(self, plotter):
        assert plotter._get_valid_views("8_views") == ["8_views"]
        assert plotter._get_valid_views(["lateral", "medial"]) == ["lateral", "medial"]

    def test_invalid_views(self, plotter):
        with pytest.raises(ValueError, match="No valid views"):
            plotter._get_valid_views("bogus")

    def test_views_configuration(self, plotter):
        assert sorted(plotter.views_conf) == sorted(
            f"{hemi}-{view}" for hemi in ("lh", "rh") for view in SINGLE_VIEWS
        )
        for camera in plotter.views_conf.values():
            assert {"title", "view", "azimuth", "elevation", "zoom"} <= set(camera)

    def test_every_layout_view_has_a_camera(self, plotter):
        for layout in plotter.layouts_conf.values():
            for view_id in layout["views"]:
                assert view_id.replace("merg", "lh") in plotter.views_conf


class TestRemoveDuplicatedViews:
    def test_dorsal_views_share_the_camera(self, plotter):
        views = ["lh-dorsal", "rh-dorsal", "lh-lateral", "rh-lateral"]
        assert plotter._remove_duplicated_views(views) == [
            "lh-dorsal",
            "lh-lateral",
            "rh-lateral",
        ]

    def test_merged_views_use_the_left_camera(self, plotter):
        assert plotter._remove_duplicated_views(["merg-dorsal", "lh-dorsal"]) == [
            "merg-dorsal"
        ]

    def test_order_is_kept(self, plotter):
        views = ["rh-medial", "lh-lateral", "merg-caudal"]
        assert plotter._remove_duplicated_views(views) == views

    def test_empty(self, plotter):
        assert plotter._remove_duplicated_views([]) == []


class TestTitles:
    @pytest.mark.parametrize(
        "view_id, title",
        [
            ("lh-lateral", "Left hemisphere: Lateral view"),
            ("rh-medial", "Right hemisphere: Medial view"),
            ("merg-dorsal", "Dorsal view"),
            ("dorsal", "Dorsal"),
        ],
    )
    def test_subplot_title(self, view_id, title):
        assert cltvis.BrainPlotter._build_subplot_title(view_id) == title

    def test_scene_titles_mention_the_side_only_when_repeated(self):
        titles = cltvis.BrainPlotter._build_scene_titles(
            ["lh-lateral", "rh-lateral", "lh-dorsal", "lh-medial", "rh-medial"]
        )
        assert titles == [
            "Left lateral view",
            "Right lateral view",
            "Dorsal view",
            "Left medial view",
            "Right medial view",
        ]

    def test_scene_titles_without_hemisphere(self):
        assert cltvis.BrainPlotter._build_scene_titles(["dorsal", "merg-ventral"]) == [
            "Dorsal view",
            "Ventral view",
        ]

    def test_scene_titles_empty(self):
        assert cltvis.BrainPlotter._build_scene_titles([]) == []


######################################################################################################
class TestFigureConfiguration:
    def test_get_figure_config(self, plotter):
        conf = plotter.get_figure_config()
        assert conf["background_color"] == "white"
        assert conf["title_font_size"] == 11

    def test_update_figure_config(self, plotter, capsys):
        plotter.update_figure_config(background_color="black", title_font_size=14)
        assert plotter.figure_conf["background_color"] == "black"
        assert plotter.figure_conf["title_font_size"] == 14
        assert "title_font_size: 11 → 14" in capsys.readouterr().out

    def test_update_does_not_save_by_default(self, saved_plotter):
        plot, config = saved_plotter
        plot.update_figure_config(title_font_size=9)
        assert json.loads(config.read_text())["figure_conf"]["title_font_size"] == 11

    def test_update_with_auto_save(self, saved_plotter):
        plot, config = saved_plotter
        plot.update_figure_config(auto_save=True, title_font_size=9)
        assert json.loads(config.read_text())["figure_conf"]["title_font_size"] == 9

    def test_unknown_parameter(self, plotter):
        with pytest.raises(ValueError, match="Invalid parameter 'bogus_param'"):
            plotter.update_figure_config(bogus_param=1)

    @pytest.mark.parametrize(
        "kwargs",
        [{"title_font_size": 1000}, {"title_font_size": 2}, {"mesh_ambient": 5.0}],
    )
    def test_values_out_of_range(self, plotter, kwargs):
        with pytest.raises(ValueError, match="must be between"):
            plotter.update_figure_config(**kwargs)

    @pytest.mark.parametrize(
        "kwargs", [{"title_font_size": "big"}, {"title_shadow": "yes"}]
    )
    def test_values_of_wrong_type(self, plotter, kwargs):
        with pytest.raises(TypeError, match="must be of type"):
            plotter.update_figure_config(**kwargs)

    @pytest.mark.parametrize(
        "kwargs, error",
        [
            ({"background_color": "black", "title_font_size": 1000}, ValueError),
            ({"background_color": "black", "title_font_size": "big"}, TypeError),
            ({"background_color": "black", "bogus_param": 1}, ValueError),
            ({"title_font_size": 1000, "background_color": "black"}, ValueError),
        ],
    )
    def test_failed_update_leaves_the_configuration_unchanged(
        self, plotter, kwargs, error
    ):
        before = dict(plotter.figure_conf)
        with pytest.raises(error):
            plotter.update_figure_config(**kwargs)
        assert plotter.figure_conf == before

    def test_list_options(self, plotter, capsys):
        plotter.list_figure_config_options()
        assert "title_font_size" in capsys.readouterr().out


class TestThemes:
    def test_available_themes_listing(self, plotter, capsys):
        plotter.list_available_themes()
        out = capsys.readouterr().out
        for theme in ("dark", "light", "high_contrast", "minimal", "publication"):
            assert theme in out

    def test_theme_configuration(self, plotter):
        assert list(plotter.themes_conf) == [
            "default",
            "dark",
            "light",
            "high_contrast",
            "minimal",
            "publication",
            "colorful",
        ]

    def test_apply_theme(self, plotter):
        assert plotter.figure_conf["background_color"] == "white"
        plotter.apply_theme("dark")
        for key, value in plotter.themes_conf["dark"].items():
            if key != "description":
                assert plotter.figure_conf[key] == value
        assert plotter.figure_conf["background_color"] != "white"

    def test_apply_theme_does_not_save_by_default(self, saved_plotter):
        plot, config = saved_plotter
        plot.apply_theme("dark")
        saved = json.loads(config.read_text())["figure_conf"]["background_color"]
        assert saved == "white"

    def test_apply_theme_with_auto_save(self, saved_plotter):
        plot, config = saved_plotter
        plot.apply_theme("dark", auto_save=True)
        saved = json.loads(config.read_text())["figure_conf"]["background_color"]
        assert saved == plot.figure_conf["background_color"] != "white"

    def test_unknown_theme(self, plotter):
        with pytest.raises(ValueError, match="not recognized"):
            plotter.apply_theme("nope")

    def test_preview_does_not_apply(self, plotter, capsys):
        before = dict(plotter.figure_conf)
        plotter.preview_theme("dark")
        assert plotter.figure_conf == before
        assert "plotter.apply_theme('dark')" in capsys.readouterr().out

    def test_preview_unknown_theme(self, plotter):
        with pytest.raises(ValueError, match="not found"):
            plotter.preview_theme("nope")

    def test_reset_figure_config(self, plotter):
        plotter.apply_theme("dark")
        plotter.update_figure_config(title_font_size=20)
        plotter.reset_figure_config(auto_save=False)
        default = plotter.themes_conf["default"]
        for key, value in default.items():
            if key != "description":
                assert plotter.figure_conf[key] == value


class TestSaveConfig:
    def test_save_to_explicit_path(self, plotter, tmp_path):
        out = tmp_path / "custom.json"
        plotter.save_config(out)
        assert str(plotter.config_file) == str(out)
        assert sorted(json.loads(out.read_text())) == [
            "figure_conf",
            "layouts_conf",
            "objs_conf",
            "themes_conf",
            "views_conf",
        ]

    def test_round_trip(self, plotter, tmp_path):
        plotter.update_figure_config(title_font_size=18, background_color="gray")
        out = tmp_path / "custom.json"
        plotter.save_config(str(out))
        loaded = cltvis.BrainPlotter(out)
        assert loaded.figure_conf["title_font_size"] == 18
        assert loaded.figure_conf["background_color"] == "gray"
        assert loaded.views_conf == plotter.views_conf

    def test_save_without_path_reuses_the_configuration_file(self, saved_plotter):
        plot, config = saved_plotter
        plot.update_figure_config(title_font_size=12)
        plot.save_config()
        assert json.loads(config.read_text())["figure_conf"]["title_font_size"] == 12


######################################################################################################
class TestPrepareRgba:
    rgba = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5]])

    def test_unchanged_by_default(self):
        out = cltvis.BrainPlotter._prepare_rgba(self.rgba)
        assert np.array_equal(out, self.rgba)

    def test_alpha_is_removed_without_opacity(self):
        out = cltvis.BrainPlotter._prepare_rgba(self.rgba, use_opacity=False)
        assert out.shape == (2, 3)

    def test_constant_opacity(self):
        out = cltvis.BrainPlotter._prepare_rgba(self.rgba, opacity=0.3)
        assert np.allclose(out[:, 3], 0.3)
        assert np.array_equal(out[:, :3], self.rgba[:, :3])

    def test_opacity_in_the_0_255_range(self):
        rgba = np.array([[255, 0, 0, 255]], dtype=np.uint8)
        out = cltvis.BrainPlotter._prepare_rgba(rgba, opacity=0.5)
        assert out.dtype == np.uint8
        assert out[0, 3] == 127

    def test_rgb_input_gets_an_alpha_channel(self):
        out = cltvis.BrainPlotter._prepare_rgba(
            np.array([[1.0, 0.0, 0.0]]), opacity=0.3
        )
        assert out.shape == (1, 4)
        assert out[0, 3] == pytest.approx(0.3)

    def test_input_is_not_modified(self):
        before = self.rgba.copy()
        cltvis.BrainPlotter._prepare_rgba(self.rgba, opacity=0.1)
        assert np.array_equal(self.rgba, before)


class TestSubplotCamera:
    def test_camera_parameters(self, plotter, fake):
        plotter._set_subplot_camera(fake, "lh-lateral")
        camera = plotter.views_conf["lh-lateral"]
        assert fake.camera_position == camera["view"]
        assert fake.camera.azimuth == camera["azimuth"]
        assert fake.camera.elevation == camera["elevation"]
        assert fake.camera.zoom_factor == camera["zoom"]

    def test_merged_views_use_the_left_hemisphere_camera(self, plotter, fake):
        plotter._set_subplot_camera(fake, "merg-dorsal")
        assert fake.camera_position == plotter.views_conf["lh-dorsal"]["view"]
        assert fake.camera.zoom_factor == plotter.views_conf["lh-dorsal"]["zoom"]

    def test_unknown_view(self, plotter, fake):
        with pytest.raises(KeyError):
            plotter._set_subplot_camera(fake, "lh-bogus")


class TestAddObjectToPlotter:
    def test_surface(self, plotter, fake, surface):
        plotter._add_object_to_plotter(fake, surface)
        kind, args, kwargs = fake.calls[0]
        assert kind == "mesh"
        assert kwargs["scalars"] == "rgba" and kwargs["rgb"] is True
        assert kwargs["show_scalar_bar"] is False
        assert kwargs["ambient"] == plotter.figure_conf["mesh_ambient"]
        assert kwargs["show_edges"] == plotter.objs_conf["surface"]["show_edges"]
        assert kwargs["edge_color"] == (0, 0, 0)

    def test_surface_opacity_does_not_modify_the_object(self, plotter, fake, surface):
        plotter._add_object_to_plotter(fake, surface, opacity=0.5)
        sent = fake.calls[0][1][0].point_data["rgba"]
        assert np.allclose(sent[:, 3], 0.5)
        assert np.allclose(surface.mesh.point_data["rgba"][:, 3], 1.0)

    def test_surface_without_opacity(self, plotter, fake, surface):
        plotter._add_object_to_plotter(fake, surface, use_opacity=False)
        assert fake.calls[0][1][0].point_data["rgba"].shape == (4, 3)

    def test_point_cloud(self, plotter, fake):
        cloud = cltpts.PointsCloud(points=np.random.default_rng(0).random((5, 3)))
        cloud.point_data["rgba"] = np.tile([0.0, 1.0, 0.0, 1.0], (5, 1))
        plotter._add_object_to_plotter(fake, cloud, opacity=0.4)
        kind, args, kwargs = fake.calls[0]
        assert kind == "points"
        assert kwargs["point_size"] == plotter.objs_conf["points"]["spheres_radius"]
        assert kwargs["render_points_as_spheres"] is True
        assert np.allclose(kwargs["scalars"][:, 3], 0.4)

    @pytest.fixture
    def tractogram(self):
        rng = np.random.default_rng(0)
        tracts = nib.streamlines.ArraySequence([rng.random((5, 3)), rng.random((7, 3))])
        tract = clttract.Tractogram(
            tracts=tracts,
            affine=np.eye(4),
            header=nib.streamlines.TrkFile.create_empty_header(),
        )
        tract.data_per_point["rgba"] = nib.streamlines.ArraySequence(
            [
                np.tile([1.0, 0.0, 0.0, 1.0], (5, 1)),
                np.tile([1.0, 0.0, 0.0, 1.0], (7, 1)),
            ]
        )
        return tract

    def test_tractogram_as_lines(self, plotter, fake, tractogram):
        plotter.objs_conf["tracts"]["tubes"] = False
        plotter._add_object_to_plotter(fake, tractogram)
        kind, args, kwargs = fake.calls[0]
        poly = args[0]
        assert kind == "mesh" and kwargs["line_width"] == 2
        assert poly.n_points == 12
        # [n_points, idx...] for each streamline
        assert poly.lines.tolist() == [5, 0, 1, 2, 3, 4, 7, 5, 6, 7, 8, 9, 10, 11]

    def test_tractogram_as_tubes(self, plotter, fake, tractogram):
        plotter.objs_conf["tracts"]["tubes"] = True
        plotter._add_object_to_plotter(fake, tractogram)
        poly = fake.calls[0][1][0]
        assert poly.n_points > 12
        assert "rgba" in poly.point_data

    def test_unsupported_object(self, plotter, fake):
        with pytest.raises(TypeError, match="got str"):
            plotter._add_object_to_plotter(fake, "not an object")
        assert fake.calls == []


class TestAddColorbars:
    def test_nothing_to_add(self, plotter, fake):
        plotter._add_colorbars(fake, None)
        plotter._add_colorbars(fake, [])
        assert fake.calls == []

    def test_false_entries_are_skipped(self, plotter, fake):
        plotter._add_colorbars(fake, [False, False])
        assert fake.calls == []

    def test_categorical_maps_have_no_colorbar(self, plotter, fake):
        plotter._add_colorbars(fake, [{"position": (0, 1), "colormap": "colortable"}])
        assert [call[0] for call in fake.calls] == ["subplot"]
        assert fake.calls[0][1] == (0, 1)


######################################################################################################
class FakeColorbarPlotter:
    """Plotter that keeps the scalar bar actors, with no rendering."""

    window_size = (3440, 1440)

    def __init__(self):
        self.actors = []

    def subplot(self, *args):
        pass

    def set_background(self, *args):
        pass

    def add_mesh(self, *args, **kwargs):
        vtk = pytest.importorskip("vtk")
        mapper = type("Mapper", (), {"lookup_table": vtk.vtkLookupTable()})()
        return type("Actor", (), {"mapper": mapper, "visibility": True})()

    def add_actor(self, actor):
        self.actors.append(actor)


class TestColorbarAndMapOrder:
    def test_maps_follow_the_requested_order(self):
        maps = {"Labels": 1, "Scalar1": 2, "Scalar2": 3}  # colortable map first
        ordered = cltvis.visutils.order_maps_dict(
            maps, ["Scalar1", "Labels", "Scalar2"]
        )
        assert list(ordered) == ["Scalar1", "Labels", "Scalar2"]
        assert ordered["Labels"] == 1

    def test_unknown_map_names_are_skipped(self):
        assert cltvis.visutils.order_maps_dict({"a": 1}, ["b", "a"]) == {"a": 1}

    def test_font_scale_follows_the_window_and_is_bounded(self):
        scale = cltvis.visutils.colorbar_font_scale
        assert scale((1920, 1080)) == 1.0
        assert scale((3840, 2160)) == 2.0
        assert scale((3440, 1440)) == pytest.approx(1.33)  # the height is the limit
        assert scale((300, 200)) == 0.75
        assert scale((20000, 20000)) == 2.5

    def test_colorbar_font_sizes_come_from_the_configuration(self, plotter):
        plotter.update_figure_config(colorbar_title_font_size=20, colorbar_font_size=13)
        fake = FakeColorbarPlotter()
        cltvis.visutils.add_colorbar(
            plotter, fake, (0, 0), 0.0, 1.0, "map", "viridis", "Title", "vertical"
        )
        scale = cltvis.visutils.colorbar_font_scale(fake.window_size)
        bar = fake.actors[0]
        assert bar.GetTitleTextProperty().GetFontSize() == round(20 * scale)
        assert bar.GetLabelTextProperty().GetFontSize() == round(13 * scale)
        assert bar.GetUnconstrainedFontSize()

    def test_horizontal_colorbar(self, plotter):
        fake = FakeColorbarPlotter()
        cltvis.visutils.add_colorbar(
            plotter, fake, (0, 0), 0.0, 1.0, ["map"], "viridis", "T", "horizontal"
        )
        assert len(fake.actors) == 1


class FakePvPlotter(FakeColorbarPlotter):
    """Stands in for pyvista.Plotter in BrainPlotter.plot: nothing is rendered."""

    def __init__(self, **kwargs):
        super().__init__()
        self.shape = kwargs["shape"]
        self.renderers = [None] * (self.shape[0] * self.shape[1])
        self.camera = FakeCamera()
        self.camera_position = None
        self.meshes = []
        self.window_size = kwargs["window_size"]

    def add_mesh(self, mesh, *args, **kwargs):
        self.meshes.append(mesh)
        return super().add_mesh(mesh, *args, **kwargs)

    def add_points(self, *args, **kwargs):
        pass

    def add_text(self, *args, **kwargs):
        pass

    def link_views(self, *args, **kwargs):
        pass


class TestPlotMapOrder:
    def test_colortable_map_between_scalar_maps(
        self, plotter, surface, monkeypatch, tmp_path
    ):
        # With a colortable map in the middle of map_names, the layout used to give
        # a scalar map the colortable settings (range_color=None) and plot() failed.
        surface.mesh.point_data["Scalar1"] = np.array([0.0, 1.0, 2.0, 3.0])
        surface.mesh.point_data["Scalar2"] = np.array([3.0, 2.0, 1.0, 0.0])
        surface.mesh.point_data["Labels"] = np.array([1, 2, 1, 2])
        surface.colortables["Labels"] = {
            "color_table": cltsurf.create_surface_colortable(["red", "blue"])[
                "color_table"
            ]
        }
        created = []

        def make_plotter(**kwargs):
            created.append(FakePvPlotter(**kwargs))
            return created[0]

        monkeypatch.setattr(cltvis.pv, "Plotter", make_plotter)
        monkeypatch.setattr(cltvis.visutils, "finalize_plot", lambda *args: None)
        plotter.plot(
            objs2plot=surface,
            map_names=["Scalar1", "Labels", "Scalar2"],
            views=["lateral"],
            window_size=(900, 300),
            save_path=str(tmp_path / "out.png"),
        )
        assert len(created[0].meshes) >= 3  # one mesh per map, all of them drawn


######################################################################################################
def make_surface(with_labels: bool = True):
    """Small surface with two scalar maps and, optionally, a categorical one."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    surf = cltsurf.Surface(vertices=vertices, faces=faces, color="#ff0000", name="t")
    surf.mesh.point_data["A"] = np.array([0.0, 1.0, 2.0, 3.0])
    surf.mesh.point_data["B"] = np.array([3.0, 2.0, 1.0, 0.0])
    if with_labels:
        surf.mesh.point_data["Labels"] = np.array([1, 2, 1, 2])
        surf.colortables["Labels"] = {
            "color_table": cltsurf.create_surface_colortable(["red", "blue"])[
                "color_table"
            ]
        }
    return surf


@pytest.fixture
def fake_pyvista(monkeypatch):
    """BrainPlotter.plot with a fake plotter, no rendering and no monitor."""
    created = []

    def make_plotter(**kwargs):
        created.append(FakePvPlotter(**kwargs))
        return created[-1]

    monkeypatch.setattr(cltvis.pv, "Plotter", make_plotter)
    monkeypatch.setattr(cltvis.visutils, "finalize_plot", lambda *args, **kwargs: None)
    return created


class TestPlotLayouts:
    """Every combination of views, maps and surfaces builds a layout and draws."""

    @pytest.mark.parametrize("orientation", ["horizontal", "vertical", "grid"])
    @pytest.mark.parametrize("style", ["individual", "shared_by_map", "shared"])
    @pytest.mark.parametrize("n_objects", [1, 2, 3])
    @pytest.mark.parametrize("maps", [["A"], ["A", "B"], ["A", "Labels", "B"]])
    @pytest.mark.parametrize(
        "views", [["lateral"], ["lateral", "medial"], "8_views", ["dorsal"] * 4]
    )
    def test_layout(
        self, plotter, fake_pyvista, views, maps, n_objects, style, orientation
    ):
        # The position of the colorbars and their presence follow the combination
        n = len(maps) + n_objects + len(views)
        objs = [make_surface() for _ in range(n_objects)]
        plotter.plot(
            objs2plot=objs[0] if n_objects == 1 else objs,
            map_names=maps,
            views=views,
            views_orientation=orientation,
            colorbar_style=style,
            colorbar_position=["right", "bottom"][n % 2],
            colorbar=n % 3 != 0,
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes  # something was drawn


######################################################################################################
def make_point_cloud():
    cloud = cltpts.PointsCloud(points=np.random.default_rng(0).random((5, 3)))
    cloud.point_data["A"] = np.linspace(0.0, 1.0, 5)
    return cloud


class TestPlotHemispheres:
    @pytest.mark.parametrize("views", ["dorsal", ["lateral", "medial"], "8_views"])
    @pytest.mark.parametrize("colorbar", [True, False])
    @pytest.mark.parametrize("position", ["right", "bottom"])
    def test_scalar_map(self, plotter, fake_pyvista, views, colorbar, position):
        plotter.plot_hemispheres(
            make_surface(),
            make_surface(),
            map_name="A",
            views=views,
            colorbar=colorbar,
            colorbar_position=position,
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes

    def test_limits_range_and_title(self, plotter, fake_pyvista):
        plotter.plot_hemispheres(
            make_surface(),
            make_surface(),
            map_name="A",
            vmin=0.0,
            vmax=3.0,
            range_min=0.5,
            range_max=2.5,
            colormap="viridis",
            colorbar_title="My map",
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes

    def test_categorical_map_and_lists(self, plotter, fake_pyvista):
        plotter.plot_hemispheres(
            [make_surface(), make_surface()],
            [make_surface(), make_surface()],
            map_name="Labels",
            views=["lateral", "medial"],
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes

    def test_configuration_file(self, plotter, fake_pyvista, capsys):
        plotter.plot_hemispheres(
            make_surface(),
            make_surface(),
            map_name="A",
            config_file={"figure_conf": {"title_font_size": 9}},
            window_size=(900, 300),
        )
        assert plotter.figure_conf["title_font_size"] == 9

    def test_invalid_configuration_file_is_reported(
        self, plotter, fake_pyvista, capsys
    ):
        plotter.plot_hemispheres(
            make_surface(),
            make_surface(),
            map_name="A",
            config_file=5,
            window_size=(900, 300),
        )
        assert "Error loading configuration file" in capsys.readouterr().out


class TestPlotScene:
    def test_single_surface(self, plotter, fake_pyvista):
        plotter.plot_scene(make_surface(), window_size=(900, 300))
        assert fake_pyvista[0].meshes

    @pytest.mark.parametrize("views", ["dorsal", ["lateral", "medial"], "8_views"])
    @pytest.mark.parametrize("colorbar", [True, False])
    def test_several_objects(self, plotter, fake_pyvista, views, colorbar):
        plotter.plot_scene(
            [make_surface(), make_surface(), make_point_cloud()],
            scene_config={0: {"map_name": "A", "opacity": 0.5}, 2: {"map_name": "A"}},
            views=views,
            colorbar=colorbar,
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes

    def test_configuration_by_map_name(self, plotter, fake_pyvista):
        plotter.plot_scene(
            [make_surface(), make_surface()],
            scene_config={
                "A": {"colormap": "viridis", "v_limits": (0.0, 3.0)},
                "B": {"v_range": (0.5, 2.5)},
            },
            window_size=(900, 300),
        )
        assert fake_pyvista[0].meshes

    def test_invalid_configuration_file_is_reported(
        self, plotter, fake_pyvista, capsys
    ):
        plotter.plot_scene(make_surface(), config_file=5, window_size=(900, 300))
        assert "Error loading configuration file" in capsys.readouterr().out


######################################################################################################
@pytest.fixture
def agg_backend():
    import matplotlib
    import matplotlib.pyplot as plt

    previous = matplotlib.get_backend()
    plt.switch_backend("Agg")
    yield plt
    plt.close("all")
    plt.switch_backend(previous)


class TestCarpetPlot:
    @pytest.fixture
    def data(self):
        return np.random.default_rng(0).standard_normal((12, 30))

    @pytest.fixture
    def names(self):
        return [f"Cortex_{i}" for i in range(8)] + [f"Cereb_{i}" for i in range(4)]

    def test_default_plot(self, agg_backend, data):
        out = cltvis.create_carpet_plot(data)
        assert out["fig"] is not None and out["ax_top"] is None
        assert out["im"].get_array().shape == data.shape
        assert out["ax_carpet"].get_xlabel() == "Volume index"

    def test_time_axis(self, agg_backend, data):
        out = cltvis.create_carpet_plot(data, tr=2.0)
        assert out["ax_carpet"].get_xlabel() == "Time (s)"
        out = cltvis.create_carpet_plot(
            data, time_points=np.arange(30) * 0.5, x_label="Seconds"
        )
        assert out["ax_carpet"].get_xlabel() == "Seconds"

    def test_groups_by_index_and_name(self, agg_backend, data, names):
        groups = {"Cortex": list(range(4)), "Cerebellum": ["Cereb", 5]}
        out = cltvis.create_carpet_plot(
            data,
            names,
            groups=groups,
            group_colors=["#ff0000", "#0000ff"],
            groups_title="Systems",
        )
        assert out["fig"] is not None and out["cbar"] is not None

    def test_groups_with_the_default_colors(self, agg_backend, data, names):
        out = cltvis.create_carpet_plot(
            data, names, groups={"A": [0, 1, 2], "B": [3, 4]}, unknown_color="#222222"
        )
        assert out["fig"] is not None

    def test_motion_and_global_signal_panels(self, agg_backend, data):
        fd = np.abs(np.random.default_rng(1).standard_normal(30))
        gs = np.random.default_rng(2).standard_normal(30)
        for kwargs in (
            {"fd_trace": fd},
            {"global_signal": gs},
            {"fd_trace": fd, "global_signal": gs},
        ):
            out = cltvis.create_carpet_plot(data, fd_threshold=0.8, **kwargs)
            assert out["ax_top"] is not None

    def test_color_scale_options(self, agg_backend, data):
        for kwargs in (
            {"normalize_rows": False},
            {"center_colormap": False},
            {"vmax": 2.0},
            {"show_structure_names": False, "cmap": "viridis"},
        ):
            assert cltvis.create_carpet_plot(data, **kwargs)["fig"] is not None

    def test_save_to_file(self, agg_backend, data, tmp_path):
        target = tmp_path / "carpet.png"
        cltvis.create_carpet_plot(data, save_path=target, dpi=50)
        assert target.is_file()

    def test_region_time_series(self, agg_backend, data, names):
        series = cltparc.RegionTimeSeries(data, region_names=names)
        out = cltvis.create_carpet_plot(series)
        labels = [t.get_text() for t in out["ax_carpet"].get_yticklabels()]
        assert labels == [] or set(labels) <= set(names)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"data": np.zeros(5)},
            {"data": np.zeros((3, 4)), "structure_names": ["a"]},
            {"data": np.zeros((3, 4)), "fd_trace": np.zeros(2)},
            {"data": np.zeros((3, 4)), "global_signal": np.zeros(9)},
        ],
    )
    def test_invalid_input(self, agg_backend, kwargs):
        with pytest.raises(ValueError):
            cltvis.create_carpet_plot(**kwargs)


######################################################################################################
class TestSurfacePlot:
    """Surface.plot goes through BrainPlotter.plot, here with the fake plotter."""

    @pytest.fixture(autouse=True)
    def no_monitor(self, monkeypatch):
        monkeypatch.setattr(
            cltvis.visutils.cltplot, "get_current_monitor_size", lambda: (900, 300)
        )

    def test_default_map(self, fake_pyvista):
        make_surface().plot()
        assert fake_pyvista[0].meshes

    @pytest.mark.parametrize("views", ["lateral", ["lateral", "medial"], "4_views"])
    @pytest.mark.parametrize("maps", ["A", ["A", "B"], ["A", "Labels"]])
    def test_maps_and_views(self, fake_pyvista, views, maps):
        make_surface().plot(maps=maps, views=views, cmap="viridis")
        assert fake_pyvista[0].meshes

    def test_rendering_options(self, fake_pyvista):
        make_surface().plot(
            maps="A",
            smooth=True,
            smooth_iterations="5",  # converted to int
            show_edges=True,
            edge_color=(255, 0, 0, 255),
            line_width=2,  # converted to float
            vmin=0.5,
            vmax=2.5,
            range_min=1.0,
            range_max=2.0,
            use_opacity=True,
            opacity=0.5,
            colorbar_title="Title",
            colorbar_position="right",
        )
        assert fake_pyvista[0].meshes

    def test_colorbar_is_decided_for_colortable_maps(self, fake_pyvista):
        make_surface().plot(maps="Labels", cmap=None)
        assert fake_pyvista[0].meshes

    def test_with_a_configuration_dictionary(self, fake_pyvista):
        config = cltvis.BrainPlotter().get_figure_config()
        full = cltvis.visutils.load_configs(
            cltsurf.__file__.replace("surfacetools.py", "config/viz_views.json")
        )
        assert config and full
        make_surface().plot(maps="A", config=full)
        assert fake_pyvista[0].meshes


######################################################################################################
# Image slices in plot_scene
######################################################################################################
def make_volume():
    """Distance to the center (mm) on a 2 mm grid, a red outline sphere and a mask sphere."""
    pv = pytest.importorskip("pyvista")
    x, y, z = np.mgrid[:40, :40, :40]
    data = 2.0 * np.sqrt((x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -40
    vol = cltvol.Volume(data, affine)
    vol.add_outline(pv.Sphere(radius=20), name="s", color="red", width=2)
    vol.set_mask(pv.Sphere(radius=30, theta_resolution=40, phi_resolution=40))
    return vol


@pytest.fixture
def image_slice():
    return make_volume().cutaway((0, 0, 0), "S")[0]


class TestImageSliceInScenes:
    def test_default_configuration_is_gray_between_the_display_limits(
        self, image_slice
    ):
        config = visutils.create_final_object_config(
            [image_slice, make_surface()], maps_config=None
        )
        assert config[0]["map_name"] == "default"
        assert config[0]["colormap"] == "gray"
        assert config[0]["v_limits"] == pytest.approx(image_slice.clim)

    def test_configuration_by_map_name_and_by_index(self, image_slice):
        config = visutils.create_final_object_config(
            [image_slice],
            maps_config={
                "intensity": {"objects": [0], "colormap": "bone", "v_limits": (0, 50)}
            },
        )
        assert config[0]["colormap"] == "bone"
        assert config[0]["v_limits"] == (0, 50)
        config = visutils.create_final_object_config(
            [image_slice], maps_config={0: {"map_name": "intensity", "opacity": 0.5}}
        )
        assert config[0]["colormap"] == "gray" and config[0]["opacity"] == 0.5

    def test_colors_are_added_to_a_copy(self, image_slice):
        colored = visutils.prepare_obj_for_plotting(
            image_slice, "default", "gray", vmin=0, vmax=40
        )
        assert colored is not image_slice
        assert "rgba" not in image_slice.mesh.point_data
        rgb = np.asarray(colored.mesh.point_data["rgba"], dtype=float)
        assert np.allclose(rgb[:, 0], rgb[:, 1]) and np.allclose(rgb[:, 1], rgb[:, 2])
        # gray levels follow the intensities
        order = np.argsort(colored.intensity)
        assert np.all(np.diff(rgb[order, 0]) >= 0)
        assert rgb[order[0], 0] < rgb[order[-1], 0]

    def test_unknown_map_of_a_slice(self, image_slice):
        with pytest.raises(ValueError, match="only the 'intensity' map"):
            visutils.prepare_obj_for_plotting(image_slice, "thickness", "gray")

    def test_slice_and_its_outline_tubes(self, plotter, fake, image_slice):
        colored = visutils.prepare_obj_for_plotting(image_slice, "default", "gray")
        plotter._add_object_to_plotter(fake, colored, opacity=0.5)
        (kind, args, kwargs), *tubes = fake.calls
        assert kind == "mesh" and kwargs["lighting"] is False and kwargs["rgb"]
        # colors are 0-255 integers: opacity 0.5 gives an alpha of 127
        assert np.allclose(
            np.asarray(args[0].point_data["rgba"])[:, 3], 0.5 * 255, atol=1
        )
        assert len(tubes) == 1  # one outline
        tube_kwargs = tubes[0][2]
        assert tube_kwargs["color"] == (1.0, 0.0, 0.0)
        # tube radius: width x outline_radius_scale
        tube = tubes[0][1][0]
        rim = image_slice.outlines["s"]["mesh"]
        assert tube.bounds[5] - tube.bounds[4] == pytest.approx(2 * 2 * 0.25, rel=0.05)
        assert tube.n_points > rim.n_points

    def test_empty_slice_draws_nothing(self, plotter, fake):
        vol = make_volume()
        vol.set_mask(pytest.importorskip("pyvista").Sphere(radius=5))
        empty = vol.cutaway((0, 0, 30), "S")[0]
        assert empty.is_empty
        colored = visutils.prepare_obj_for_plotting(empty, "default", "gray")
        plotter._add_object_to_plotter(fake, colored)
        assert fake.calls == []

    def test_configuration_without_a_slices_section(self, plotter, fake, image_slice):
        plotter.objs_conf.pop("slices")
        colored = visutils.prepare_obj_for_plotting(image_slice, "default", "gray")
        plotter._add_object_to_plotter(fake, colored)
        assert len(fake.calls) == 2

    def test_plot_scene_with_slices_and_surfaces(self, plotter, fake_pyvista):
        vol = make_volume()
        faces = vol.cutaway((0, 0, 0), "LAS")
        shell = vol.get_outline_surface("s").clip((0, 0, 0), "LAS")
        plotter.plot_scene(faces + [shell], views="dorsal", window_size=(600, 600))
        # 3 slices, 3 rims and the shell
        assert len(fake_pyvista[0].meshes) == 7
        assert all("rgba" not in face.mesh.point_data for face in faces)


######################################################################################################
# Views given as a direction in plot_scene
######################################################################################################
class TestDirectionViews:
    parse = staticmethod(cltvis.BrainPlotter._parse_scene_views)

    def test_names_are_unchanged(self):
        assert self.parse("dorsal") == (["dorsal"], [])
        assert self.parse(["lateral", "medial"]) == (["lateral", "medial"], [])
        assert self.parse("8_views") == (["8_views"], [])

    @pytest.mark.parametrize(
        "views", [(-1, 1, 0.8), [-1, 1, 0.8], np.array([-1, 1, 0.8])]
    )
    def test_a_direction(self, views):
        names, directions = self.parse(views)
        assert names == [] and len(directions) == 1
        d = directions[0]
        np.testing.assert_allclose(
            d["direction"], np.array([-1, 1, 0.8]) / np.sqrt(2.64)
        )
        np.testing.assert_allclose(d["up"], (0, 0, 1))
        assert d["zoom"] == 1.0 and d["title"] == ""

    def test_view_from_above_has_anterior_up(self):
        (d,) = self.parse((0, 0, 1))[1]
        np.testing.assert_allclose(d["up"], (0, 1, 0))

    def test_a_dict(self):
        (d,) = self.parse(
            {"direction": (1, 0, 0), "up": (0, 0, 2), "zoom": 1.5, "title": "Right"}
        )[1]
        np.testing.assert_allclose(d["direction"], (1, 0, 0))
        np.testing.assert_allclose(d["up"], (0, 0, 1))
        assert d["zoom"] == 1.5 and d["title"] == "Right"

    def test_a_mixed_list(self):
        names, directions = self.parse(["lateral", (1, 0, 0), {"direction": (0, 1, 0)}])
        assert names == ["lateral"]
        np.testing.assert_allclose(directions[0]["direction"], (1, 0, 0))
        np.testing.assert_allclose(directions[1]["direction"], (0, 1, 0))

    @pytest.mark.parametrize(
        "views,match",
        [
            ([(1, 0)], "Invalid view"),
            ((0, 0, 0), "cannot be zero"),
            ({"direction": (0, 0, 1), "up": (0, 0, -3)}, "parallel"),
            ({"direction": (1, 0, 0), "angle": 3}, "Unknown keys"),
            ({"up": (0, 0, 1)}, "needs a 'direction'"),
            ({"direction": (1, 0, 0), "zoom": 0}, "positive"),
            ({"direction": (1, 0, np.nan)}, "3 numbers"),
            (5, "views must be"),
        ],
    )
    def test_invalid_views(self, views, match):
        with pytest.raises(ValueError, match=match):
            self.parse(views)

    def test_plot_scene_with_a_name_and_a_direction(
        self, plotter, fake_pyvista, monkeypatch
    ):
        cameras = []
        monkeypatch.setattr(
            cltvis.BrainPlotter,
            "_set_direction_camera",
            staticmethod(lambda pl, settings: cameras.append(settings)),
        )
        plotter.plot_scene(
            make_surface(),
            views=["dorsal", {"direction": (-1, 1, 0.8), "title": "Notch"}],
            colorbar=False,
            window_size=(600, 300),
        )
        assert list(fake_pyvista[0].shape) == [1, 2]
        assert len(fake_pyvista[0].meshes) == 2  # the surface, in each subplot
        assert len(cameras) == 1 and cameras[0]["title"] == "Notch"


class TestPrintOptions:
    """transparent_background and scale of the image saved by plot_scene."""

    def test_options_are_passed_to_finalize_plot(
        self, plotter, fake_pyvista, monkeypatch, tmp_path
    ):
        received = []
        monkeypatch.setattr(
            cltvis.visutils,
            "finalize_plot",
            lambda *args, **kwargs: received.append(kwargs),
        )
        plotter.plot_scene(
            make_surface(),
            colorbar=False,
            save_path=str(tmp_path / "scene.png"),
            window_size=(300, 300),
            transparent_background=True,
            scale=2,
        )
        assert received == [{"transparent_background": True, "scale": 2}]

    def test_defaults_keep_an_opaque_image_at_window_size(
        self, plotter, fake_pyvista, monkeypatch, tmp_path
    ):
        received = []
        monkeypatch.setattr(
            cltvis.visutils,
            "finalize_plot",
            lambda *args, **kwargs: received.append(kwargs),
        )
        plotter.plot_scene(
            make_surface(),
            colorbar=False,
            save_path=str(tmp_path / "scene.png"),
            window_size=(300, 300),
        )
        assert received == [{"transparent_background": False, "scale": 1}]

    @pytest.mark.parametrize("scale", [0, -1, 1.5, "2", True, None])
    def test_invalid_scale(self, plotter, fake_pyvista, scale):
        with pytest.raises(ValueError, match="positive integer"):
            plotter.plot_scene(make_surface(), save_path="scene.png", scale=scale)
        assert fake_pyvista == []  # refused before any rendering

    def test_integer_scale_from_numpy(self):
        cltvis.BrainPlotter._check_print_options("scene.png", False, np.int64(3))

    @pytest.mark.parametrize(
        "save_path,options",
        [
            (None, {"transparent_background": True}),
            ("scene.svg", {"transparent_background": True}),
            ("scene.html", {"scale": 2}),
        ],
    )
    def test_options_ignored_outside_raster_images_warn(
        self, plotter, fake_pyvista, save_path, options
    ):
        with pytest.warns(UserWarning, match="only apply to raster images"):
            plotter.plot_scene(
                make_surface(),
                colorbar=False,
                save_path=save_path,
                window_size=(300, 300),
                **options,
            )

    def test_no_warning_by_default(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            cltvis.BrainPlotter._check_print_options(None, False, 1)
            cltvis.BrainPlotter._check_print_options("scene.svg", False, 1)
            cltvis.BrainPlotter._check_print_options("scene.png", True, 4)
