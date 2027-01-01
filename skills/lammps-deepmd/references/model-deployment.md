# Load the pair style and verify the native runtime

Use `dp skills read deepmd-install references/native.md` when installing
LAMMPS or building a plugin. Run these checks inside the same module,
container or batch job used for simulation. Record the executable, package
versions, launcher and archive name. The archive must be a compiled `.pt2`
for the target device. To export a checkpoint and select one task, see
`dp skills read deepmd-freeze`.

```sh
command -v python
command -v dp
command -v lmp
dp --version
lmp -h > lammps.help
```

## Choose one source of pair styles

**Installed wheels.** Use the `lmp` command from the matching environment.
Its launcher can discover the plugin via the `lammps.plugins` entry point.
Identify its directory with the entry point check in
`dp skills read deepmd-install references/native.md`. Look for
`libdeepmd_lmpplugin.so` there on Linux. An unrelated system `lmp`
may use a different installation.

**Native plugin.** Use a shared LAMMPS build with the `PLUGIN` package.
Match the LAMMPS release and build configuration, including MPI, integer
sizes, C++ ABI and Kokkos settings. First follow **Use an existing SDK** in
`dp skills read deepmd-install references/native.md` to locate the model
runtime, LibTorch and any GPU libraries in this job. Check that both
`ldd` reports resolve all dependencies. A successful `plugin list` only
confirms registration. The first model load exercises these libraries.

On Linux set `plugin_root` to the absolute installation prefix containing
`lib/libdeepmd_lmp.so`. Enable autoload in every job.

```sh
test -f "$plugin_root/lib/deepmd_lmp/dpplugin.so"
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
```

The directory contains a link to the library. For either plugin method,
inspect registrations in a real process.

```sh
printf 'plugin list\n' | lmp -log none
```

Expect `pair style plugin deepmd`. Check `deepmd/kk` separately for Kokkos.
To isolate loading errors, disable autoload and load the absolute
library path before any pair command. The native
Linux example below uses `model.pt2` and `check_water.py` from
`dp skills read lammps-deepmd`. Run it in `water/`.

```sh
(
    unset LAMMPS_PLUGIN_PATH
    printf 'plugin load "%s/lib/libdeepmd_lmp.so"\n' "$plugin_root" > in.explicit
    printf 'plugin list\ninclude deployment/lammps/in.lammps\n' >> in.explicit
    lmp -var style deepmd -var model model.pt2 -var tag explicit \
        -log explicit.log -in in.explicit > explicit.screen 2>&1
) && DEVICE=cpu python check_water.py model.pt2 explicit
```

For other inputs using explicit loading, keep the `plugin load` line at
the top of each input. With a **built-in** pair style, find `deepmd` in
the pair styles of `lammps.help` and skip plugin commands and autoload.

## Identify the libraries actually used

A registered pair style still has to load the compiled program. On a
glibc Linux host, trace the loader while evaluating the frame. Start with
the files prepared by `dp skills read lammps-deepmd`. For a GPU job, use
the same two `LD_DEBUG` settings on its actual `lmp` command instead.

```sh
trace=$(mktemp -d)
LD_DEBUG=libs LD_DEBUG_OUTPUT="$trace/loader" \
    lmp -var style deepmd -var model model.pt2 -var tag trace \
    -log trace.log -in deployment/lammps/in.lammps > trace.screen 2>&1
grep -E 'calling init: .*(dpplugin|deepmd|liblammps|libmpi\.|libtorch\.)' "$trace"/loader.*
```

Inspect the initialized library paths for the process that opened the model.
Look for the intended plugin, `libdeepmd_runtime`, `libdeepmd_op_pt`, LibTorch
and MPI. A split install can have separate plugin and SDK prefixes. Confirm
they belong to the same build set. Check `trace.screen` for the model
filename, cutoff and type count. Compare `SDK library path` with the
loaded SDK directory. A CUDA build can load a CPU model. Check the archive's recorded target
and communication support with `dp show model.pt2 deployment`.

Check dependencies with `ldd` on the file that this job loaded.

- For a wheel, set `wheel_lib` to the directory from the entry point and
  run `ldd "$wheel_lib/libdeepmd_lmpplugin.so"`.
- For a standalone plugin, follow the `dpplugin.so` link and run
  `ldd "$plugin_root/lib/libdeepmd_lmp.so"`.
- For a built-in style, run `ldd "$(command -v lmp)"` if the command
  resolves to the executable. For a launcher script, inspect the binary
  it runs. Include the linked LAMMPS library in the check.

| Symptom                                                              | Check first                                                                                                                                                                                                                                                     |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unknown pair style or missing registration                           | Check the executable and `PLUGIN` package. Use explicit loading to reveal a wrong directory or missing dependency.                                                                                                                                              |
| Missing library, undefined symbol or duplicate operator registration | Check the initialized paths and dependencies above. Remove stale SDK or wheel overrides from the job environment. Match LibTorch, MPI and the host ABI.                                                                                                         |
| Style exists but model cannot load                                   | Check the archive in Python. `LAMMPS_PLUGIN_PATH` locates pair styles. For a separately installed model runtime, set `DP_BACKEND_PLUGIN_PATH` to the directory containing `libdeepmd_runtime.so`. Keep its operators and matching LibTorch on the library path. |
| Unsupported archive, operator or device                              | Match the model producer, native runtime, device and precision. Regenerate the package from the original checkpoint on the target stack if necessary.                                                                                                           |

## Test the CPU decomposition

Use an MPI-enabled SDK, LAMMPS and plugin with the same MPI installation
as the launcher. Retain the default communication support when freezing.
Avoid `--single-rank` for a model that exchanges features. Start with
`comm_style brick`, the default. Allocate enough CPU cores for each rank.

```sh
export DEVICE=cpu OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
mpiexec -n 2 lmp -var style deepmd -var model model.pt2 -var tag cpu2 \
    -log cpu2.log -in deployment/lammps/in.lammps > cpu2.screen 2>&1 &&
python check_water.py model.pt2 cpu2
```

Confirm two MPI tasks sharing one system in `cpu2.screen`. Compare both
one- and two-rank outputs with Python, including the forces on atoms near
partition boundaries. Multiple independent serial simulations indicate a
launcher or MPI mismatch. For rank-to-GPU placement and device
communication use `dp skills read lammps-deepmd references/gpu.md`.
