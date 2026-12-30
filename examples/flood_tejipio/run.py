"""Rain of May 2022 over the lower Tejipió (Recife, Brazil), solved with ANUGA.

A run to check the chain, not a flood map to be used: no drains, no infiltration, no flow from the river upstream, and
no bed under the water. With --tide the sea and the estuary have the level of a CSV; without it the four sides are
walls. See README.md for the data.

    python examples/flood_tejipio/run.py --data <folder> --out <new folder> --start 2022-05-24T21:00 --hours 2
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.flood_inputs import (
    area_rain,
    flood_case,
    open_passage,
    read_cemaden_rain,
    read_level,
    read_terrain,
    tide_boundary,
)

TILES = [f"MDT-SC-25-V-A-III-1-NO-F-{k}.tif" for k in ("I", "II", "III", "IV")]
BOUNDS = (286_480.0, 9_101_360.0, 293_440.0, 9_106_040.0)       # SIRGAS 2000 / UTM 25S [m]
# where the sides cross water in the terrain: below 1.3 m and connected to the sea or to the estuary [m]
WATER = [("right", None), ("bottom", (291_000.0, 293_440.0)), ("top", (289_480.0, 289_800.0)),
         ("top", (290_440.0, 292_360.0)), ("top", (293_160.0, 293_440.0))]
# where the terrain closes water that goes on: under the road in OpenStreetMap, and open river in the satellite image.
# The level [m] is an assumption, near that of the water beside it in the terrain; nobody measured these passages
PASSAGES = {
    "Jordao under Av. General Mac Artur": ([(290_406, 9_102_732), (290_465, 9_102_779), (290_540, 9_102_829),
                                            (290_560, 9_102_853)], 0.7),
    "canal under Via Mangue": ([(290_614, 9_102_700), (290_620, 9_102_808), (290_584, 9_102_854),
                                (290_560, 9_102_853)], 0.7),
    "strip across the Tejipio": ([(289_330, 9_105_690), (289_420, 9_105_800)], 0.7)}
VALIDATION = datetime(2022, 5, 28)                              # reserved: this script does not touch it


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the PE3D tiles and the Cemaden CSV")
    parser.add_argument("--rain", default="data.csv", help="name of the Cemaden CSV in that folder")
    parser.add_argument("--out", type=Path, required=True, help="a folder that does not exist yet")
    parser.add_argument("--start", type=datetime.fromisoformat, default=datetime(2022, 5, 24), help="local time")
    parser.add_argument("--hours", type=float, default=48.0)
    parser.add_argument("--cell", type=float, default=40.0, help="terrain and mesh cell [m]")
    parser.add_argument("--manning", type=float, default=0.05, help="one roughness for the whole area")
    parser.add_argument("--tide", type=Path, help="CSV with horario_local and nivel_IBGE_m; without it, no tide")
    parser.add_argument("--tide-shift", type=float, default=0.0, help="added to the tide [m], to test the vertical datum")
    parser.add_argument("--open-passages", action="store_true", help="open the canals that the terrain closes")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    end = args.start + timedelta(hours=args.hours)
    if end > VALIDATION:
        parser.error("28 May 2022 is reserved for validation")

    terrain = read_terrain([args.data / t for t in TILES], BOUNDS, args.cell)
    closed, passages = terrain.elevation, []
    for name, (line, level) in PASSAGES.items() if args.open_passages else ():
        opened = open_passage(terrain, line, level)
        passages.append({"name": name, "level_m": level, "corners_lowered": int((opened.elevation < closed).sum()
                                                                                - (terrain.elevation < closed).sum())})
        terrain = opened
    gauges, rejected = read_cemaden_rain(args.data / args.rain, args.start, end, central_meridian=-33)
    rain, share = area_rain(gauges, terrain)
    tide, sides = None, []
    if args.tide:
        tide = read_level(args.tide, args.start, end, time_column="horario_local", level_column="nivel_IBGE_m")
        tide = [[t, level + args.tide_shift] for t, level in tide]
        sides = [tide_boundary(terrain, side, tide, between) for side, between in WATER]
    case = flood_case(terrain, rain, args.hours * 3600, manning=args.manning, boundary_conditions=sides)
    t, rate = np.array([*rain, [args.hours * 3600, 0.0]]).T
    summary = {"start_local": args.start.isoformat(), "end_local": end.isoformat(), "cell_m": args.cell,
               "manning": args.manning, "triangles": 4 * case.mesh["nx"] * case.mesh["ny"],
               "terrain_without_data": float(terrain.missing.mean()),
               "rain_mm": float(rate[:-1] @ np.diff(t) / 3600), "peak_mm_h": float(rate.max()),
               "tide_m": [min(v for _, v in tide), max(v for _, v in tide)] if tide else None,
               "tide_shift_m": args.tide_shift if tide else None,
               "passages_opened": passages, "gauge_share": share, "gauges_left_out": rejected}
    args.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not args.prepare_only:
        solver = get_solver("anuga", workdir=args.out / "case")
        solver.prepare(case)
        solver.run()
        status = solver.wait()
        summary["state"] = status.state.name
        if status.state.name != "CONVERGED":
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            raise SystemExit(status.explain())
        result = solver.results()
        summary.update({k: float(v) for k, v in result.scalars.items()}, elapsed_s=status.elapsed_s)
        depth_map(result, terrain, args.out / "max_depth.png", summary)
        print({k: summary[k] for k in ("rain_volume", "boundary_volume", "final_volume", "volume_error", "max_depth", "elapsed_s")})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def depth_map(result, terrain, path: Path, summary: dict) -> None:
    """The deepest water of each cell, in classes, over the shaded ground."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap

    ny, nx = terrain.elevation.shape
    col = np.minimum(result.coords["x"] // terrain.cell, nx - 2).astype(int)
    row = np.minimum(result.coords["y"] // terrain.cell, ny - 2).astype(int)
    deep = np.zeros((ny - 1, nx - 1))
    np.maximum.at(deep, (row, col), result.fields["max_depth"])         # four triangles in each cell
    sea = terrain.missing[:-1, :-1]
    extent = [v / 1000 for v in (terrain.x[0], terrain.x[-1], terrain.y[0], terrain.y[-1])]
    ground = LightSource(315, 45).hillshade(np.clip(terrain.elevation, 0, 15), vert_exag=15, dx=terrain.cell,
                                            dy=terrain.cell)
    levels = [0.05, 0.1, 0.3, 0.5, 1.0, 1.5]
    colors = ListedColormap(["#9bd3f5", "#3b9be0", "#1450b4", "#8e2bbf", "#e0218a"])
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(ground, origin="lower", extent=extent, cmap="gray", vmin=-0.6, vmax=1.1)
    ax.imshow(np.where(sea, 1.0, np.nan), origin="lower", extent=extent, cmap=ListedColormap(["#d9d2c0"]))
    water = ax.imshow(np.ma.masked_where((deep < levels[0]) | sea, deep), origin="lower", extent=extent, cmap=colors,
                      norm=BoundaryNorm(levels, colors.N, clip=True), interpolation="nearest")
    fig.colorbar(water, ax=ax, label="maximum depth [m]", shrink=0.7, spacing="uniform")
    what = "Rain and provisional tide" if summary["tide_m"] else "Rain only, no tide"
    what += ", canals opened" if summary["passages_opened"] else ""
    ax.set(title=f"{what}, no drains: {summary['start_local']} to {summary['end_local']}\n"
                 f"{summary['rain_mm']:.0f} mm, cells of {summary['cell_m']:g} m; not validated (beige: sea, no data)",
           xlabel="E [km]", ylabel="N [km]", aspect="equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    fig.savefig(path, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
