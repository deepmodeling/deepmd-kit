# Load the pair style and verify the native runtime

Use `dp skills read deepmd-install references/lammps.md` when installing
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

## Load the external plugin

Use a shared LAMMPS build with the `PLUGIN` package. Match the host
release and build configuration, including MPI, integer sizes, C++ ABI
and Kokkos settings. Use `dp skills read deepmd-install references/native.md`
to locate the SDK, LibTorch and any required GPU libraries in this job.
A successful `plugin list` confirms registration. Load the intended
program and evaluate a frame to check the runtime.

On Linux set `PLUGIN` to the absolute installation prefix containing
`lib/libdeepmd_lmp.so`. Enable autoload in every job.

```sh
test -f "$PLUGIN/lib/deepmd_lmp/dpplugin.so"
export LAMMPS_PLUGIN_PATH="$PLUGIN/lib/deepmd_lmp"
```

The directory contains a link to the library. Inspect registrations in a real process.

```sh
printf 'plugin list\n' | lmp -log none
```

Expect `pair style plugin deepmd`. Check `deepmd/kk` separately for Kokkos.
To isolate loading errors, disable autoload and load the absolute
library path before any pair command. The native
Linux example below uses `model.pt2` and the bundled
`deployment/lammps/water/check.py`. Run it in `water/`.

```sh
(
    unset LAMMPS_PLUGIN_PATH
    printf 'plugin load "%s/lib/libdeepmd_lmp.so"\n' "$PLUGIN" > in.explicit
    printf 'plugin list\ninclude deployment/lammps/water/in.lammps\n' >> in.explicit
    lmp -var style deepmd -var model model.pt2 -var tag explicit \
        -log explicit.log -in in.explicit > explicit.screen 2>&1
) && DEVICE=cpu python -m deployment.lammps.water.check model.pt2 explicit
```

For other inputs using explicit loading, keep the `plugin load` line at
the top of each input.

## Identify the libraries actually used

A registered pair style still has to load the compiled program. On a
glibc Linux host, trace the loader while evaluating the frame. Start with
the files prepared by `dp skills read deepmd-lammps`. For a GPU job, use
the same two `LD_DEBUG` settings on its actual `lmp` command instead.

```sh
trace=$(mktemp -d)
LD_DEBUG=libs LD_DEBUG_OUTPUT="$trace/loader" \
    lmp -var style deepmd -var model model.pt2 -var tag trace \
    -log trace.log -in deployment/lammps/water/in.lammps > trace.screen 2>&1
grep -E 'calling init: .*(dpplugin|deepmd|liblammps|libmpi\.|libtorch\.)' "$trace"/loader.*
```

Inspect the initialized library paths for the process that opened the model.
Look for the intended plugin, `libdeepmd`, LibTorch and MPI. A split
install can have separate plugin and SDK prefixes. Check that the SDK
and its dependencies match the plugin and LAMMPS. Check `trace.screen`
for the model filename, cutoff and type count. Confirm the target and
available entries with `dp show model.pt2 deployment`.

Check dependencies on the plugin that this job loaded. With the layout
above, follow the `dpplugin.so` link and run

```sh
ldd "$PLUGIN/lib/libdeepmd_lmp.so"
```

| Symptom                                                              | Check first                                                                                                                                           |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unknown pair style or missing registration                           | Check the executable and `PLUGIN` package. Use explicit loading to reveal a wrong directory or missing dependency.                                    |
| Missing library, undefined symbol or duplicate operator registration | Check the initialized paths and dependencies above. Remove stale library paths from the job environment. Match LibTorch, MPI and the host ABI.        |
| Style exists but model cannot load                                   | Check the archive in Python. `LAMMPS_PLUGIN_PATH` locates pair styles. Check the SDK's `libdeepmd` and matching LibTorch on the library search path.  |
| Unsupported archive, operator or device                              | Match the model producer, native runtime, device and precision. Regenerate the package from the original checkpoint on the target stack if necessary. |

## Test the CPU decomposition

Use the same MPI installation for LAMMPS, its plugin and the launcher.
Check `dp show model.pt2 deployment --json` for a CPU domain entry
compatible with the requested outputs and exchanges. Use this example
only if the program supports that layout. Start with
`comm_style brick`, the default. Allocate enough CPU cores for each rank.

```sh
export DEVICE=cpu OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
mpiexec -n 2 lmp -var style deepmd -var model model.pt2 -var tag cpu2 \
    -log cpu2.log -in deployment/lammps/water/in.lammps > cpu2.screen 2>&1 &&
python -m deployment.lammps.water.check model.pt2 cpu2
```

Confirm two MPI tasks sharing one system in `cpu2.screen`. Compare both
one- and two-rank outputs with Python, including the forces on atoms near
partition boundaries. Multiple independent serial simulations indicate a
launcher or MPI mismatch. For rank-to-GPU placement and device
communication use `dp skills read deepmd-lammps references/gpu.md`.
