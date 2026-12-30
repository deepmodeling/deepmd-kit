# Charge density reference data

`dpa2/input.json` and `dpa3/input.json` describe the `density` fitting network
and the `grid_density` loss. These files and `dptest_density_script.py` record
the input and evaluation conventions. Density training and inference are
unavailable in this runtime.

The bundled QM9 systems in `dataset/qm9` contain 20 training frames and
5 validation frames. Each frame has 24 atoms and 125 grid points. In addition
to the usual `deepmd/npy` files, each `set.000` directory contains

| File          | Shape                 | Contents                       |
| ------------- | --------------------- | ------------------------------ |
| `grid.npy`    | `(nframes, ngrid, 3)` | Grid point coordinates         |
| `density.npy` | `(nframes, ngrid, 1)` | Charge density at those points |

Each system uses a fixed positive grid size. The size may vary between
systems. The final model type, `X`, denotes grid centers. Only real atoms
are neighbors, so the data type map may omit `X`. For a descriptor with
per-type neighbor limits, the last limit must be zero. A positive
`env_protection` keeps inverse distances finite when grid points coincide
with atoms.

The evaluation script samples frames from each system and pairs the
predicted density with the reference label at each grid point. Its prediction
array has shape `(nframes, ngrid)` before flattening.
