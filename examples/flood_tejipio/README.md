# Flood of May 2022 in the lower Tejipió, Recife

Rain measured by Cemaden over the PE3D terrain, solved with ANUGA through `get_solver("anuga")`.

```bash
pip install "pinneapple[anuga]"
python examples/flood_tejipio/run.py --data <folder> --out <new folder> --start 2022-05-24T23:00 --hours 2
```

`--prepare-only` checks the terrain and the rain without solving. Without `--start` and `--hours` the period is
24 and 25 May 2022, local time. 28 May is reserved for validation and the script refuses it.

## Data

Not in the repository; the terms of redistribution were not checked. Put them in one folder:

| File | Source |
|---|---|
| `MDT-SC-25-V-A-III-1-NO-F-I.tif` to `-IV.tif` | [PE3D](https://www.srhs.pe.gov.br/programas-acoes/pe3d), terrain model, 1 m, SIRGAS 2000 / UTM 25S |
| `data.csv` | [Cemaden](https://mapainterativo.cemaden.gov.br/), Recife, May 2022, times in UTC |

## What this run does not have

- Tide, drains, infiltration, or the flow of the river from upstream. The four sides are walls, so all the rain stays.
- The bed under the water: the terrain model gives the water surface. The open sea has no data and takes the nearest level.
- Buildings: the terrain model is the bare ground.
- Any comparison with measured water. The map is a check of the chain, not a flood map.
