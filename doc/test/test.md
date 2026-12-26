# Test a model

The frozen model can be used in many ways. The most straightforward test can be performed using `dp test`. A typical usage of `dp test` is

```bash
dp test -m graph.pb -s /path/to/system -n 30
```

where `-m` gives the tested model, `-s` the path to the tested system and `-n` the number of tested frames. Several other command line options can be passed to `dp test`, which can be checked with

```bash
$ dp test --help
```

An explanation will be provided

```{program-output} dp test -h

```

For an energy or spin-energy model with symmetric virial labels, use:

```bash
dp test -m model.pt2 -s /path/to/system --symm-virial
```

The command compares symmetric virials and the corresponding stresses in both
metrics and detail files. Logs and detail headers include `# symm_v=1`; metric
columns and filenames are unchanged. The option is off by default and is not
inferred from the model or its training input. It works with every backend
supported by energy-model testing.

## Compare energy and force errors across systems

```bash
dp test -m graph.pb -s /path/to/system -d run_sysA
```

Plot only frames with reference labels. A zero can be a real value or a placeholder. Match labels and atom counts to the output rows. Store periodic and nonperiodic frames in separate LMDB datasets, even when their atom counts differ. Each dataset uses the periodicity of its first retained frame for all atom-count groups.

For mixed atom counts, `dp test` appends groups to the same energy and force files in increasing order of atom count. Without `--shuffle-test`, frames within each group retain their input order.

- **Energy:** Plot column 2 (predicted total energy) against column 1 (reference) in `run_sysA.e.out`. Compare offsets from the equality line within each system. Use `run_sysA.e_peratom.out` to compare energies per atom.
- **Force (non-spin models):** In `run_sysA.f.out`, plot each predicted component (columns 4–6) against its reference (columns 1–3). Exclude atoms with input type `-1` (padding).
- **Per-atom values:** `run_sysA.e_peratom.out` and `run_sysA.v_peratom.out` divide each frame’s totals by its real atom count, excluding padding. Frames with no real atoms have `NaN` rows and do not contribute to per-atom errors.
- **Multiple systems:** One invocation appends all systems to the same files. Use distinct suffix-free prefixes such as `run_sysA` and `run_sysB` for separate invocations. Both `run.A` and `run.B` write to `run.e.out`.

## Evaluate stress

For periodic energy-model test systems with reference virials, `dp test` reports stress MAE and RMSE in eV/Å³. It computes both tensors as $\sigma=-\mathrm{virial}/V$ using each frame's cell volume, with positive stress in tension. The final summary pools the component errors across systems. Each nonsingular frame contributes nine components: MAE averages their absolute errors, and RMSE takes the square root of their mean squared error.

With `-d detail`, `dp test` writes `detail.s.out` only when it has both reference and predicted stresses. Each row describes one frame. The first nine columns are the reference stress and the next nine are the prediction. Both use the order `xx xy xz yx yy yz zx zy zz`.

## Evaluate descriptors

The descriptors of a model can be evaluated and saved using `dp eval-desc`. A typical usage of `dp eval-desc` is

```bash
dp eval-desc -m graph.pb -s /path/to/system -o desc
```

where `-m` gives the model file, `-s` the path to the system directory or LMDB dataset (or `-f` for a datafile containing paths to systems or LMDB datasets), and `-o` the output directory where descriptor files will be saved. Use `--dtype` to choose the output precision (`fp32`, `fp64`, or `native`; default `native`). The descriptors for each system will be saved as `.npy` files with the format `desc/(system_name).npy` (for mixed-`nloc` LMDB datasets, frames are grouped in ascending `nloc` order and ascending LMDB storage order within each group, and saved as `desc/(system_name)_nloc(N).npy`). Each descriptor file contains a 3D array with shape (nframes, natoms, ndesc).

Several other command line options can be passed to `dp eval-desc`, which can be checked with

```bash
$ dp eval-desc --help
```

An explanation will be provided

```{program-output} dp eval-desc -h

```
