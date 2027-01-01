# Run a GPU model with host or Kokkos neighbors

Use `dp skills read deepmd-freeze references/gpu.md` to freeze a compressed
DPA4C Nano model as `water-gpu.pt2`, check its recorded target and compare
it against the checkpoint. Work in `water/` with `check_water.py` from
`dp skills read lammps-deepmd`. Check the pair style, SDK and runtime
dependencies in the job environment with
`dp skills read lammps-deepmd references/model-deployment.md`.

## Select the devices

Keep the export shell and its one visible GPU for the single-GPU check.
For the two-rank example, expose both assigned GPUs to each rank in the
same order, or use one distinct visible GPU per rank as described below.
Follow the freeze guide for physical GPU selection. To inspect the
mapping inside a job, run the following once per process.

```sh
python - <<'PY'
import os
import torch

print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
for i in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(i)
    print(i, device.name, device.uuid)
PY
dp show water-gpu.pt2 type-map deployment
```

Confirm the assigned UUIDs, `cuda` target, `dpa_canonical` layout and
elements O and H. Set `DEVICE=cuda:0`
for Python on the first visible GPU. LAMMPS selects a GPU independently.
The compiled package fixes the device type. Changing `DEVICE` cannot
move a CPU package to a GPU.

## Choose where LAMMPS builds neighbors

With the ordinary `deepmd` pair style the host supplies neighbors and the
CUDA model runs on the GPU. Use this path for bounded neighborhoods or
when LAMMPS lacks the Kokkos pair style.

```sh
export DEVICE=cuda:0
lmp -var style deepmd -var model water-gpu.pt2 -var tag gpu \
    -log gpu.log -in deployment/lammps/in.lammps > gpu.screen 2>&1 &&
python check_water.py water-gpu.pt2 gpu
```

Inspect `gpu.screen` for one MPI task, `Model files (1): water-gpu.pt2`
and `pair deepmd` in the neighbor list. With one visible GPU, its local
index is zero. To check kernel execution, see the profiling steps below.

For device neighbors, verify CUDA in the Kokkos configuration of
`lmp -h` and registration of `deepmd/kk`. Use a full-neighborhood CUDA
package and set `atom_modify map yes` before `read_data`.

<!-- kk-device -->

Run the compressed water example on one rank.

```sh
lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk \
    -log kk.log -in deployment/lammps/in.lammps > kk.screen 2>&1
```

Check `kk.screen` for `pair deepmd/kk` and `kokkos_device`. To use the
second of two visible GPUs, set `-k on g 1 d 1` and `DEVICE=cuda:1`
for the Python comparison.

<!-- /kk-device -->

After a successful run, check the same model and frame in Python.

```sh
python check_water.py water-gpu.pt2 kk
```

## Run two ranks on one node

Use the same MPI stack for the launcher, LAMMPS, plugin and SDK. Keep
the default communication settings at export and the default brick
communicator in LAMMPS. Assign one GPU per rank. For this example both
ranks must see the same two assigned GPUs in the same order.

```sh
export OMP_NUM_THREADS=1
trace=$(mktemp -d) &&
mpiexec -n 2 env DP_PROFILER="$trace/step" lmp -k on g 2 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk2 \
    -log kk2.log -in deployment/lammps/in.lammps > kk2.screen 2>&1 &&
grep -H -E 'event=(geometry|replay) ' "$trace"/step.*.log &&
DEVICE=cuda:0 python check_water.py water-gpu.pt2 kk2
```

Check `kk2.screen` for one two-task simulation with `pair deepmd/kk` and
`kokkos_device`. Match each rank's geometry and runtime records by process
and device. Expect indices 0 and 1. If the scheduler exposes one distinct
GPU per rank, use `-k on g 1` instead. Both files then end in `.gpu0.log`.
Compare the visible GPU UUIDs inside each task using the site's
rank-tagged launcher. Verify placement during a short run with
`nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv`. If two ranks
use the same physical GPU, fix the allocation or visibility before timing.

For host neighbors omit `-k`, `-sf` and `-pk`, and set `-var style deepmd`.
The CUDA package then uses the node-local rank modulo the number of
visible GPUs. Keep `gpu/aware off` for Kokkos MPI transfers through host
memory unless the MPI installation can pass CUDA device buffers directly.
Retest one frame after changing the rank layout, communication settings or
Newton flags. Check the atom count, total energy, per-ID forces and virial
against the single-rank reference.

## Optional execution diagnostics

### Identify kernels at step zero

To confirm which compressed CUDA kernels execute inside LAMMPS, collect
a kernel trace when NVIDIA Nsight Systems is available. Keep the Kokkos
arguments identical to the numerical check. In particular, use
`-k on g 1 d 1` in the profiling command as well when targeting the second
visible GPU.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    -o water-kk lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag profile \
    -log profile.log -in deployment/lammps/in.lammps > profile.screen 2>&1 &&
nsys stats --report cuda_gpu_kern_sum water-kk.nsys-rep > kernels.txt &&
grep deepmd_dpa4c kernels.txt
```

Look for nonzero launches of the DPA4C forward and force kernels such
as `deepmd_dpa4c::forward_kernel` and `deepmd_dpa4c::edge_backward_kernel`.
If the report is empty, check profiler permissions, trace coverage,
archive settings and the loaded operator library. A compiled target alone
cannot establish which kernels ran.

Kernel names vary with the build. The `deepmd_dpa4c` filter is specific
to this example. A `run 0` check can show kernel launches but has no
subsequent steps to establish CUDA graph replay.

### Check replay over multiple steps

For a compact canonical graph, use `input.nvt.lammps` from “Test the
integrator” in `dp skills read lammps-deepmd references/commands-and-workflow.md`.
Reuse the file if already extracted. Keep the same Kokkos and device
settings. Use fresh log and trajectory names. The input includes the
same step-zero check and advances two steps.

```sh
trace=$(mktemp -d) &&
DP_PROFILER="$trace/kktrace" lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var trajectory replay.lammpstrj \
    -log replay.log -in input.nvt.lammps > replay.screen 2>&1
```

Inspect `kktrace.<host>.<pid>.gpu<device>.log` in `$trace`. Where available,
`event=geometry` identifies the rank and owned atom count (192 here).
Expect `state=eager` during warm-up. Look for `event=replay` with
`state=graph` after warm-up. If it is absent, check the recorded reason
and repeat over more steps with a stable workload. Numerical agreement
alone cannot confirm replay.

## Resolve unsupported combinations

- A CUDA-enabled Kokkos host requires the matching CUDA Kokkos plugin.
  `deepmd/kk/host` cannot run this device path. On other execution spaces
  use the ordinary pair style with a compatible model runtime.
- For `deepmd/kk` ensembles, match cutoff, graph layout, edge precision and
  presence of long-range terms. For `fparam` or `aparam`, use a standard
  `graph` export. Compact graphs accept neither parameter.
  For periodic or multi-rank long-range
  runs, `deepmd/kk` needs a compact graph (`lower_input_kind=dpa_canonical`).
  Other long-range packages require one MPI rank, with `deepmd` for
  periodic systems.
- For `dpa4spin/kk` build LAMMPS with SPIN and KOKKOS. Use compact
  canonical exports with matching cutoffs. Use single-precision
  DPA4 or compressed DPA4C without frame or atom parameters. See
  `dp skills read deepmd-interactions references/spin.md` for moment conversions.
