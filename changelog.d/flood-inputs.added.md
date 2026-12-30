- `pinneapple_simulation.external_solvers.flood_inputs` prepares a real place for the ANUGA solver: GeoTIFF terrain
  tiles to a coarser grid, Cemaden rain gauges to one series in local time (gauges that failed are left out, with the
  reason), and the `SHALLOW_WATER` case. Example: `examples/flood_tejipio`.
- `flood_inputs.open_passage` lowers the ground where a terrain model shows a bridge or a culvert as a dam.
- The tide of `get_solver("anuga")` can act on stretches of a side (`"span": [from, to]`), with the rest as a wall.
