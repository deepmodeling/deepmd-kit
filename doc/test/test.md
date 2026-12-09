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

With `dp test -m graph.pb -s /path/to/system -d detail`, `detail.e.out` contains reference and predicted **total energies**, one row per frame. Plot the second column against the first and compare with the equality line. Systems with different compositions or atom counts can occupy distinct energy ranges even when their errors are small. For mixed-type data, `detail.e_peratom.out` divides by the padded atom count. Divide total energy by the number of real atoms to compare energies per real atom. Inspect the prediction minus the reference separately for each system to identify systematic offsets. For ordinary energy models, `detail.f.out` contains the three reference and three predicted force components for each atom; exclude rows with input atom type `-1` (padding) before plotting.

Use only frames with a reference label for the quantity plotted. Detail files include zero placeholders for missing energy or force labels. Summary metrics use the first set to determine label availability, so mixed availability can include placeholders or omit later labels. Within one invocation, successive systems append to the same files. Separate invocations overwrite them. Use suffix-free prefixes such as `run_sysA` and `run_sysB` to retain both results.

## Evaluate stress

For periodic energy-model test systems with reference virials, `dp test` reports stress MAE and RMSE in eV/Å³. It computes both tensors as $\sigma=-\mathrm{virial}/V$ using each frame's cell volume, with positive stress in tension. The final summary pools the component errors across systems. Each nonsingular frame contributes nine components: MAE averages their absolute errors, and RMSE takes the square root of their mean squared error.

With `-d detail`, `dp test` writes `detail.s.out` only when it has both reference and predicted stresses. Each row describes one frame. The first nine columns are the reference stress and the next nine are the prediction. Both use the order `xx xy xz yx yy yz zx zy zz`.

## Evaluate descriptors

The descriptors of a model can be evaluated and saved using `dp eval-desc`. A typical usage of `dp eval-desc` is

```bash
dp eval-desc -m graph.pb -s /path/to/system -o desc
```

where `-m` gives the model file, `-s` the path to the system directory (or `-f` for a datafile containing paths to systems), and `-o` the output directory where descriptor files will be saved. Use `--dtype` to choose the output precision (`fp32`, `fp64`, or `native`; default `native`). The descriptors for each system will be saved as `.npy` files with the format `desc/(system_name).npy`. Each descriptor file contains a 3D array with shape (nframes, natoms, ndesc).

Several other command line options can be passed to `dp eval-desc`, which can be checked with

```bash
$ dp eval-desc --help
```

An explanation will be provided

```{program-output} dp eval-desc -h

```
