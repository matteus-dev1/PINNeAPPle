"""Terrain and rain for a flood case, against small files whose answer is known."""
from datetime import datetime

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.flood_inputs import (
    Gauge,
    Terrain,
    area_rain,
    flood_case,
    open_passage,
    read_cemaden_rain,
    read_level,
    read_terrain,
    tide_boundary,
    utm,
)

START, END = datetime(2022, 5, 25, 0, 0), datetime(2022, 5, 25, 2, 0)


def _tile(path, z, left, top):
    Image = pytest.importorskip("PIL.Image")
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    tags = ImageFileDirectory_v2()
    for tag, kind, value in ((33550, 12, (1.0, 1.0, 0.0)), (33922, 12, (0.0, 0.0, 0.0, left, top, 0.0)),
                             (42113, 2, "-9999")):
        tags.tagtype[tag] = kind
        tags[tag] = value
    Image.fromarray(np.asarray(z, "float32")).save(path, tiffinfo=tags)
    return path


def _csv(path, rows):
    head = "municipio;codEstacao;uf;nomeEstacao;latitude;longitude;datahora;valorMedida"
    lines = [f"RECIFE;1;PE;{name};-8,102;-34,929;{time}.0;{value}" for name, time, value in rows]
    path.write_text("\n".join([head, *lines]), encoding="utf-8")
    return path


def _hourly(name, value="0,0"):
    return [(name, f"2022-05-25 {h:02d}:00:00", value) for h in range(2, 7)]


def test_utm_agrees_with_a_survey_mark():
    """Mark RN 2603F of IBGE: 8 03 24.00 S, 34 52 06.00 W is N 9 108 967, E 294 104 in its report."""
    east, north = utm(-(8 + 3 / 60 + 24 / 3600), -(34 + 52 / 60 + 6 / 3600), -33)
    assert (east, north) == (pytest.approx(294104, abs=1), pytest.approx(9108967, abs=1))


def test_two_tiles_become_cell_means_with_north_up(tmp_path):
    y, x = np.mgrid[3.5:-0.5:-1, 0.5:4.5]                               # the first row of an image is the north
    left = _tile(tmp_path / "a.tif", 100 + x + 10 * y, 0, 4)
    right = _tile(tmp_path / "b.tif", 100 + (x + 4) + 10 * y, 4, 4)
    t = read_terrain([left, right], (0, 0, 8, 4), 2)
    cx, cy = np.meshgrid([1, 3, 5, 7], [1, 3])
    np.testing.assert_allclose(t.elevation, 100 + cx + 10 * cy)
    np.testing.assert_allclose((t.x[0], t.y[-1]), (1, 3))
    assert not t.missing.any()


def test_missing_pixels_do_not_enter_the_mean_and_an_empty_cell_is_marked(tmp_path):
    z = np.full((4, 4), 3.0)
    z[0, 0] = z[2:, 2:] = -9999
    t = read_terrain([_tile(tmp_path / "a.tif", z, 0, 4)], (0, 0, 4, 4), 2)
    np.testing.assert_allclose(t.elevation, 3.0)
    assert t.missing.tolist() == [[False, True], [False, False]]


def test_terrain_refuses_a_place_without_data_and_a_fraction_of_a_cell(tmp_path):
    tile = _tile(tmp_path / "a.tif", np.ones((4, 4)), 0, 4)
    with pytest.raises(ValueError, match="no tile"):
        read_terrain([tile], (100, 100, 104, 104), 2)
    with pytest.raises(ValueError, match="whole number"):
        read_terrain([tile], (0, 0, 4, 3), 2)


def test_rain_moves_to_local_time_and_belongs_to_the_step_that_ends(tmp_path):
    """03:10 UTC is 00:10 in Recife, the end of the first step; 03:00 UTC is midnight and belongs to the day before."""
    rows = [*_hourly("A"), ("A", "2022-05-25 03:10:00", "1,5"), ("A", "2022-05-25 04:50:00", "2,0")]
    rows[1] = ("A", "2022-05-25 03:00:00", "9,0")
    (gauge,), rejected = read_cemaden_rain(_csv(tmp_path / "r.csv", rows), START, END, central_meridian=-33)
    assert gauge.rain_mm.tolist() == [1.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2.0, 0] and not rejected


def test_gauges_that_failed_are_left_out_with_the_reason(tmp_path):
    rows = [*_hourly("A", "4,0"), *_hourly("B", "4,0"), *_hourly("stuck"), *_hourly("stopped", "4,0")[:2]]
    gauges, rejected = read_cemaden_rain(_csv(tmp_path / "r.csv", rows), START, END, central_meridian=-33)
    assert [g.name for g in gauges] == ["A", "B"]
    assert "zero" in rejected["stuck"] and "silent" in rejected["stopped"]


def test_one_lost_hourly_report_is_forgiven_and_two_are_not(tmp_path):
    rows = [*_hourly("A", "4,0"), *_hourly("one", "4,0"), *_hourly("two", "4,0")]
    rows = [r for r in rows if r[:2] not in {("one", "2022-05-25 04:00:00"), ("two", "2022-05-25 04:00:00"),
                                            ("two", "2022-05-25 05:00:00")}]
    gauges, rejected = read_cemaden_rain(_csv(tmp_path / "r.csv", rows), START, END, central_meridian=-33)
    assert [g.name for g in gauges] == ["A", "one"] and "silent" in rejected["two"]


def test_area_rain_weighs_by_the_nearest_cells_and_keeps_the_depth():
    terrain = Terrain(x=np.arange(4.0), y=np.arange(2.0), elevation=np.zeros((2, 4)), missing=np.zeros((2, 4), bool),
                      cell=1.0)
    gauges = [Gauge("west", 0, 0, np.array([1.0, 1.0, 0.0])), Gauge("east", 2, 0, np.array([5.0, 5.0, 4.0]))]
    rows, share = area_rain(gauges, terrain)
    assert share == {"west": 0.5, "east": 0.5}                          # the cells at x = 1 are a tie: the first wins
    assert rows == [[0.0, 18.0], [1200.0, 12.0]]                        # 3, 3 and 2 mm in 10 min


def test_the_level_starts_and_ends_with_the_period(tmp_path):
    path = tmp_path / "tide.csv"
    path.write_text("local,m\n2022-05-24T23:50,1.0\n2022-05-25T00:10,2.0\n2022-05-25T02:10,0.0\n", encoding="utf-8")
    names = {"time_column": "local", "level_column": "m"}
    rows = read_level(path, START, END, **names)
    np.testing.assert_allclose(rows, [[0, 1.5], [600, 2.0], [7200, 1 / 6]])
    with pytest.raises(ValueError, match="cover"):
        read_level(path, START, datetime(2022, 5, 25, 3), **names)


def test_a_tide_between_two_coordinates_is_measured_from_the_end_of_the_side():
    t = Terrain(x=np.arange(6) * 10.0 + 500, y=np.arange(5) * 10.0 + 900, elevation=np.zeros((5, 6)),
                missing=np.zeros((5, 6), bool), cell=10.0)
    assert tide_boundary(t, "top", 1.0, (510, 999))["span"] == [10.0, 50.0]
    assert tide_boundary(t, "left", 1.0, (0, 920))["span"] == [0.0, 20.0]
    assert "span" not in tide_boundary(t, "right", 1.0)


def _dam():
    """Two basins at 0 m and a dam of 3 m between them, 8 x 7 cells of 10 m."""
    x, y = np.arange(9) * 10.0 + 500, np.arange(8) * 10.0 + 900
    z = np.zeros((8, 9))
    z[:, 3:6] = 3.0
    return Terrain(x=x, y=y, elevation=z, missing=np.zeros(z.shape, bool), cell=10.0)


def test_a_passage_lowers_only_the_corners_of_the_cells_it_crosses():
    dam = _dam()
    opened = open_passage(dam, [(515, 935), (565, 935)], 0.5)
    expected = dam.elevation.copy()
    expected[3:5, 3:6] = 0.5                                             # and the basins, below 0.5 m, stay at 0 m
    np.testing.assert_array_equal(opened.elevation, expected)
    assert dam.elevation[3, 4] == 3.0                                    # the terrain that came in is not changed


@pytest.mark.parametrize("line, level", [([(515, 935)], 0.5), ([(515, 935), (700, 935)], 0.5),
                                         ([(490, 935), (565, 935)], 0.5), ([(515, 935), (565, 935)], float("nan"))])
def test_a_passage_that_makes_no_sense_is_refused(line, level):
    with pytest.raises(ValueError):
        open_passage(_dam(), line, level)


@pytest.mark.parametrize("line", [None, [(515, 935), (565, 935)], [(515, 915), (565, 965)], [(515, 965), (565, 915)]],
                         ids=["closed", "straight", "diagonal", "other diagonal"])
def test_water_crosses_a_dam_only_through_the_passage(tmp_path, line):
    pytest.importorskip("anuga")
    from pinneapple_simulation.external_solvers import SolverState, get_solver

    terrain = _dam() if line is None else open_passage(_dam(), line, 0.0)
    solver = get_solver("anuga", workdir=tmp_path)
    solver.prepare(flood_case(terrain, 0.0, 600.0, manning=0.03, boundary_conditions=[tide_boundary(terrain, "left", 1.0)]))
    solver.run()
    assert solver.wait(timeout=300).state is SolverState.CONVERGED
    result = solver.results()
    beyond = result.fields["depth_history"][result.coords["x"] > 61, -1]
    if line is None:
        assert beyond.max() == 0
    else:
        np.testing.assert_allclose(beyond, 1.0, atol=0.02)               # the level of the tide on the other side


def test_the_case_runs_in_anuga_and_closes_the_balance(tmp_path):
    pytest.importorskip("anuga")
    from pinneapple_simulation.external_solvers import SolverState, get_solver

    x, y = np.arange(6) * 10.0, np.arange(5) * 10.0
    terrain = Terrain(x=x, y=y, elevation=np.add.outer(0.01 * y, 0.02 * x), missing=np.zeros((5, 6), bool), cell=10.0)
    solver = get_solver("anuga", workdir=tmp_path)
    solver.prepare(flood_case(terrain, [[0.0, 60.0], [600.0, 0.0]], 900.0, manning=0.03))
    solver.run()
    assert solver.wait(timeout=300).state is SolverState.CONVERGED
    result = solver.results()
    assert result.scalars["final_volume"] == pytest.approx(0.010 * 50 * 40, rel=1e-9)
    # the ground the solver used is the plane that went in, with x and y in their places
    np.testing.assert_allclose(result.fields["elevation"], 0.02 * result.coords["x"] + 0.01 * result.coords["y"],
                               atol=1e-9)
