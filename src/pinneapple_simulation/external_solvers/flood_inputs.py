"""Terrain and rain of a real place, in the form a ``SHALLOW_WATER`` case takes (see :mod:`.anuga_flood`).

* :func:`read_terrain`: GeoTIFF tiles of one projected grid to a coarser regular grid, by the mean of the pixels in each
  cell; the cells without data are filled from the nearest one and stay marked in ``Terrain.missing``;
* :func:`open_passage`: water under a bridge or in a culvert, which a terrain model shows as a dam;
* :func:`read_cemaden_rain`: the monthly CSV of Cemaden (Brazil), with times in UTC, to the rain of each gauge in local
  time, leaving out the gauges that did not work in the period, with the reason;
* :func:`area_rain`: one series for the whole area, each gauge weighted by the cells it is the nearest one to;
* :func:`read_level` and :func:`tide_boundary`: a series of the water level, and the stretch of a side where it acts;
* :func:`flood_case`: the :class:`~.contract.SolverCase` of a rectangle with that terrain and that rain.

What is lost: a mean over a cell flattens walls, kerbs and channels narrower than the cell, and one series for the area
flattens the difference between gauges. Neither the bed under water nor the drains are in a terrain model.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .contract import SHALLOW_WATER, SolverCase

__all__ = ["Terrain", "Gauge", "read_terrain", "open_passage", "read_cemaden_rain", "area_rain", "read_level",
           "tide_boundary", "flood_case", "utm"]

#: The step of the rain gauges of Cemaden [s]. A record holds the rain of the step that ends at its time.
STEP_S = 600


@dataclass(frozen=True)
class Terrain:
    """Ground level at the centres of square cells: rows along y (northwards), columns along x (eastwards)."""

    x: np.ndarray
    y: np.ndarray
    elevation: np.ndarray
    missing: np.ndarray                     # True where there was no data and the nearest value was used
    cell: float


@dataclass(frozen=True)
class Gauge:
    """A rain gauge in projected coordinates [m] and its rain in each step [mm]."""

    name: str
    x: float
    y: float
    rain_mm: np.ndarray = field(repr=False)


def utm(lat: float, lon: float, central_meridian: float) -> tuple[float, float]:
    """Easting and northing [m] on GRS80 (SIRGAS 2000, WGS 84), southern hemisphere. Snyder (1987), eqs. 8-9 to 8-13."""
    a, f, k0 = 6378137.0, 1 / 298.257222101, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    p, dl = math.radians(lat), math.radians(lon - central_meridian)
    n = a / math.sqrt(1 - e2 * math.sin(p) ** 2)
    t, c, b = math.tan(p) ** 2, ep2 * math.cos(p) ** 2, dl * math.cos(p)
    m = a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p
             - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * p)
             + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * p) - 35 * e2**3 / 3072 * math.sin(6 * p))
    east = b + (1 - t + c) * b**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * b**5 / 120
    north = m + n * math.tan(p) * (b**2 / 2 + (5 - t + 9 * c + 4 * c**2) * b**4 / 24
                                   + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * b**6 / 720)
    return 500_000.0 + k0 * n * east, 10_000_000.0 + k0 * north


def read_terrain(paths: Iterable[str | Path], bounds: tuple[float, float, float, float], cell: float) -> Terrain:
    """Mean ground level in cells of ``cell`` metres over ``bounds`` = (x min, y min, x max, y max).

    The tiles must share one projected grid in metres, north up; they may overlap. ``bounds`` must hold a whole number
    of cells."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    x0, y0, x1, y1 = bounds
    if cell <= 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("the cell must be positive and bounds must be (x min, y min, x max, y max)")
    nx, ny = round((x1 - x0) / cell), round((y1 - y0) / cell)
    if min(nx, ny) < 2 or not np.allclose([nx * cell, ny * cell], [x1 - x0, y1 - y0]):
        raise ValueError(f"bounds must hold a whole number of cells of {cell:g} m, at least 2 x 2")
    total, count = np.zeros(nx * ny), np.zeros(nx * ny)
    for path in paths:
        with Image.open(path) as image:
            tags = image.tag_v2
            if 33550 not in tags or 33922 not in tags:
                raise ValueError(f"{path} has no position (GeoTIFF scale and tie point)")
            (dx, dy), tie, nodata = tags[33550][:2], tags[33922], tags.get(42113)
            z = np.array(image, dtype=float)
        good = np.isfinite(z)
        if nodata is not None:
            good &= z != float(str(nodata).strip("\0 "))
        row, col = np.nonzero(good)
        i = np.floor((tie[3] + (col + 0.5 - tie[0]) * dx - x0) / cell).astype(int)
        j = np.floor((tie[4] - (row + 0.5 - tie[1]) * dy - y0) / cell).astype(int)
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        where = j[inside] * nx + i[inside]
        total += np.bincount(where, z[row[inside], col[inside]], nx * ny)
        count += np.bincount(where, minlength=nx * ny)
    missing = (count == 0).reshape(ny, nx)
    if missing.all():
        raise ValueError("no tile has data inside the bounds")
    z = (total / np.maximum(count, 1)).reshape(ny, nx)
    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
    return Terrain(x=x0 + (np.arange(nx) + 0.5) * cell, y=y0 + (np.arange(ny) + 0.5) * cell,
                   elevation=z[tuple(nearest)], missing=missing, cell=float(cell))


def open_passage(terrain: Terrain, line: Iterable[tuple[float, float]], level: float) -> Terrain:
    """The terrain with the ground lowered to ``level`` [m] along ``line``, a list of (x, y); lower ground stays.

    All the corners of every mesh cell of :func:`flood_case` that the line crosses are lowered: with fewer, the ground
    between them keeps a sill and the water does not pass. So the passage is at least one cell wide, which can be wider
    than the real one, and it has no roof: it never runs full like a culvert."""
    points = np.array(list(line), float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite([*points.flat, level]).all():
        raise ValueError("a passage takes two or more points (x, y) and a level, all finite")
    column, row = (points[:, 0] - terrain.x[0]) / terrain.cell, (points[:, 1] - terrain.y[0]) / terrain.cell
    ny, nx = terrain.elevation.shape
    if min(column.min(), row.min()) < 0 or column.max() > nx - 1 or row.max() > ny - 1:
        raise ValueError("the passage leaves the terrain")
    low = np.zeros((ny, nx), bool)
    for k in range(len(points) - 1):
        steps = 20 * math.ceil(max(abs(column[k + 1] - column[k]), abs(row[k + 1] - row[k]))) + 1
        i = np.minimum(np.linspace(column[k], column[k + 1], steps).astype(int), nx - 2)
        j = np.minimum(np.linspace(row[k], row[k + 1], steps).astype(int), ny - 2)
        # a step across a corner would leave two cells that touch at a point: the cell between them is lowered too
        i, j = np.r_[i, i[1:]], np.r_[j, j[:-1]]
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            low[j + a, i + b] = True
    return replace(terrain, elevation=np.where(low, np.minimum(terrain.elevation, level), terrain.elevation))


def read_cemaden_rain(path: str | Path, start: datetime, end: datetime, *, central_meridian: float,
                      utc_offset_h: float = -3.0, max_gap_s: float = 7200.0) -> tuple[list[Gauge], dict[str, str]]:
    """The gauges that worked from ``start`` to ``end`` (local time), and why each of the others was left out.

    A gauge reports every 10 min in the rain and every hour without it. The default ``max_gap_s`` forgives one
    hourly report that did not arrive; a longer silence is a failure and not dry weather. A gauge that reads zero while half of the others pass 5 mm is a failure too."""
    steps = (end - start).total_seconds() / STEP_S
    if steps < 1 or steps != int(steps):
        raise ValueError("the period must be a whole number of 10 min steps")
    shift = timedelta(hours=utc_offset_h)
    records: dict[str, list[tuple[float, float]]] = {}
    place: dict[str, tuple[float, float]] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            name = row["nomeEstacao"]
            t = (datetime.fromisoformat(row["datahora"].split(".")[0]) + shift - start).total_seconds()
            place[name] = tuple(float(row[k].replace(",", ".")) for k in ("latitude", "longitude"))
            records.setdefault(name, []).append((t, float(row["valorMedida"].replace(",", "."))))
    gauges, rejected = [], {}
    for name, rows in sorted(records.items()):
        times = np.array(sorted({t for t, _ in rows}))
        # the records around the period count: the silence may start before it or finish after it
        around = np.r_[times[times <= 0][-1:], times[(times > 0) & (times < steps * STEP_S)],
                       times[times >= steps * STEP_S][:1]]
        if len(around) < 2 or around[0] > 0 or around[-1] < steps * STEP_S or np.diff(around).max() > max_gap_s:
            rejected[name] = "silent for too long in the period"
            continue
        rain = np.zeros(int(steps))
        for t, value in rows:
            k = math.ceil(t / STEP_S) - 1
            if 0 <= k < len(rain):
                rain[k] += value
        gauges.append(Gauge(name, *utm(*place[name], central_meridian), rain))
    if gauges and np.median([g.rain_mm.sum() for g in gauges]) > 5.0:
        for g in gauges:
            if g.rain_mm.sum() == 0:
                rejected[g.name] = "reads zero while the others measure rain"
        gauges = [g for g in gauges if g.name not in rejected]
    if not gauges:
        raise ValueError("no gauge worked in the period")
    return gauges, rejected


def area_rain(gauges: Iterable[Gauge], terrain: Terrain) -> tuple[list[list[float]], Mapping[str, float]]:
    """The rain over the area as ``[[t, mm/h], ...]``, and the share of the area of each gauge (Thiessen polygons)."""
    gauges = list(gauges)
    x, y = np.meshgrid(terrain.x, terrain.y)
    nearest = np.argmin([(x - g.x) ** 2 + (y - g.y) ** 2 for g in gauges], axis=0)
    share = np.bincount(nearest.ravel(), minlength=len(gauges)) / nearest.size
    rate = share @ np.array([g.rain_mm for g in gauges]) * 3600.0 / STEP_S
    rows = [[float(k * STEP_S), float(r)] for k, r in enumerate(rate) if k == 0 or r != rate[k - 1]]
    return rows, {g.name: float(s) for g, s in zip(gauges, share, strict=True) if s > 0}


def read_level(path: str | Path, start: datetime, end: datetime, *, time_column: str,
               level_column: str) -> list[list[float]]:
    """The water level of a CSV as ``[[t, level], ...]`` from ``start`` to ``end``, which the file must cover.

    The times are taken as they are and the levels too: the zone must be that of ``start`` and the vertical reference
    that of the terrain."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = sorted(((datetime.fromisoformat(r[time_column]) - start).total_seconds(), float(r[level_column]))
                      for r in csv.DictReader(handle))
    t, level = np.array(rows, float).reshape(-1, 2).T
    duration = (end - start).total_seconds()
    if duration <= 0 or not len(t) or t[0] > 0 or t[-1] < duration:
        raise ValueError(f"{path} does not cover {start} to {end}")
    times = np.r_[0.0, t[(t > 0) & (t < duration)], duration]
    return [[float(a), float(b)] for a, b in zip(times, np.interp(times, t, level), strict=True)]


def tide_boundary(terrain: Terrain, side: str, stage, between: tuple[float, float] | None = None) -> dict:
    """A tide on ``side`` of the rectangle of :func:`flood_case`, on the whole of it or ``between`` two coordinates [m].

    ``between`` is in the coordinates of the terrain (x on the bottom and the top, y on the left and the right) and is
    cut at the ends of the side."""
    condition = {"where": side, "type": "tide", "stage": stage}
    if between is not None:
        axis = terrain.x if side in ("bottom", "top") else terrain.y
        condition["span"] = [float(v - axis[0]) for v in np.clip(between, axis[0], axis[-1])]
    return condition


def flood_case(terrain: Terrain, rain_mm_h, duration_s: float, *, manning: float, output_every_s: float = 600.0,
               boundary_conditions=()) -> SolverCase:
    """A case on the rectangle between the centres of the first and the last cells, with one mesh cell between centres."""
    ny, nx = terrain.elevation.shape
    return SolverCase(physics=SHALLOW_WATER, dimension=2,
                      geometry={"length": (nx - 1) * terrain.cell, "width": (ny - 1) * terrain.cell},
                      mesh={"nx": nx - 1, "ny": ny - 1}, material={"manning": manning},
                      boundary_conditions=list(boundary_conditions),
                      parameters={"elevation": terrain.elevation, "rain_mm_h": rain_mm_h,
                                  "duration_s": float(duration_s), "output_every_s": float(output_every_s)})
