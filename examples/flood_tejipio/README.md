# Flood of May 2022 in the lower Tejipió, Recife

Rain measured by Cemaden over the PE3D terrain, solved with ANUGA through `get_solver("anuga")`.

```bash
pip install "pinneapple[anuga]"
python examples/flood_tejipio/run.py --data <folder> --out <new folder> --start 2022-05-24T23:00 --hours 2
```

With the tide, on the stretches of the sides that cross the sea and the estuary:

```bash
python examples/flood_tejipio/run.py --data <folder> --out <new folder> --tide <tide.csv>
```

`--tide-shift` adds a constant to the tide, to see how much the vertical datum matters: that of the terrain is not
confirmed. The ground starts dry, so the first hours are the sea filling the estuary and not the event.

`--open-passages` lowers the ground where the terrain closes water that goes on: the Jordão under Avenida General Mac
Artur, a canal under Via Mangue, and a strip across the Tejipió. OpenStreetMap and a satellite image show the water; the
level of 0.7 m is an assumption, and each passage is at least one cell wide, more than the real one with 40 m cells.

`--prepare-only` checks the terrain and the rain without solving. Without `--start` and `--hours` the period is
24 and 25 May 2022, local time. 28 May is reserved for validation and the script refuses it.

## Data

Not in the repository; the terms of redistribution were not checked. Put them in one folder:

| File | Source |
|---|---|
| `MDT-SC-25-V-A-III-1-NO-F-I.tif` to `-IV.tif` | [PE3D](https://www.srhs.pe.gov.br/programas-acoes/pe3d), terrain model, 1 m, SIRGAS 2000 / UTM 25S |
| `data.csv` | [Cemaden](https://mapainterativo.cemaden.gov.br/), Recife, May 2022, times in UTC |
| tide CSV | `horario_local` and `nivel_IBGE_m`, local time and the level of the IBGE vertical datum. The one used so far is computed from the gauge of 1964-1967, not measured |

## What this run does not have

- Drains, infiltration, or the flow of the river from upstream. Without `--tide` the four sides are walls, so all the
  rain stays; with it, the sides over land are still walls and the water piles up against them.
- The bed under the water: the terrain model gives the water surface, near 0.5 m in the estuary. A tide below it leaves
  the estuary dry, and the channels carry less water than the real ones.
- Wind, waves and the rise of the sea level since the 1960s.
- Buildings: the terrain model is the bare ground.
- Any comparison with measured water. The map is a check of the chain, not a flood map.
