# Run a GPU model with host or Kokkos neighbors

Use `dp skills read deepmd-freeze references/gpu.md` to freeze a compressed
DPA4C Nano model as `water-gpu.pt2`, check its recorded target and compare
it against the checkpoint. Keep the same allocation, visible devices and
precision settings. Prepare `in.check` and `check_water.py` in `water/`
as shown in `dp skills read lammps-deepmd`. Verify plugin loading with
`dp skills read lammps-deepmd references/model-deployment.md`.

## Identify the target

Keep the scheduler's GPU assignment. For these single-GPU commands expose
one assigned NVIDIA device. On a workstation, set `CUDA_VISIBLE_DEVICES`
to the assigned GPU UUID before export and leave it unchanged. The first
visible device is logical GPU 0, even when its physical index differs.

```sh
export DEVICE=cuda:0
printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,uuid,name --format=csv
python - <<'PY'
import torch

print(torch.__version__, torch.version.cuda, torch.version.hip)
for i in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(i)
    print(i, device.name, device.uuid)
PY
dp show water-gpu.pt2 type-map
```

Confirm CUDA support, the intended UUID and elements O and H. PyTorch
can omit the `GPU-` prefix of the UUID. `DEVICE` sets the Python default.
The compiled package fixes the device type in LAMMPS.
Changing `DEVICE` cannot move a CPU export to a GPU. The model loader
prints the selected logical ordinal to standard output, which may be
absent from the LAMMPS log. Keep the screen output as well.

## Choose where LAMMPS builds neighbors

With the ordinary `deepmd` pair style the host supplies neighbors and the
CUDA model runs on the GPU. Use this path for bounded neighborhoods or
when LAMMPS lacks the Kokkos pair style.

```sh
lmp -var style deepmd -var model water-gpu.pt2 -var tag gpu \
    -log gpu.log -in in.check > gpu.screen 2>&1 &&
grep -E 'load model from|pair deepmd' gpu.screen &&
python check_water.py water-gpu.pt2 gpu
```

Expect `to gpu 0` at load time and `pair deepmd` in the neighbor list. For
the device neighbor list, verify CUDA in the Kokkos configuration of
`lmp -h` and registration of `deepmd/kk`. Use a full-neighborhood CUDA
package and set `atom_modify map yes` before `read_data`.

```sh
DP_PROFILER="$PWD/kktrace" lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk \
    -log kk.log -in in.check > kk.screen 2>&1 &&
grep -E 'KOKKOS mode|load model from|pair deepmd|kokkos_device' kk.screen &&
python check_water.py water-gpu.pt2 kk
```

Check for `load model from: water-gpu.pt2 to gpu 0`, `pair deepmd/kk`
and `kokkos_device`. Explicit `deepmd/kk` makes a missing style an error.
`-sf kk` also selects supported Kokkos variants of other commands.
The pair style uses the CUDA device selected by Kokkos. To use the second
of two visible assigned GPUs on one rank, use `-k on g 1 d 1` and verify
`to gpu 1`. Set `DEVICE=cuda:1` for the corresponding Python comparison.

For compact canonical graphs, `DP_PROFILER` records supported events in
`kktrace.<host>.<pid>.gpu<device>.log`. Check `event=geometry` for the rank
and number of owned atoms (192 here) when available. A warm-up record with
`state=eager` is normal at step zero. Look for `state=graph` on subsequent
steps before concluding that CUDA graph replay occurred.

To confirm which compressed CUDA kernels execute inside LAMMPS, collect
a kernel trace when NVIDIA Nsight Systems is available. Keep the Kokkos
arguments identical to the numerical check. In particular, use
`-k on g 1 d 1` in the profiling command as well when targeting the second
visible GPU.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    -o water-kk lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag profile \
    -log profile.log -in in.check > profile.screen 2>&1 &&
nsys stats --report cuda_gpu_kern_sum water-kk.nsys-rep > kernels.txt &&
grep deepmd_dpa4c kernels.txt
```

Look for nonzero launches of the DPA4C forward and force kernels such
as `deepmd_dpa4c::forward_kernel` and `deepmd_dpa4c::edge_backward_kernel`.
If the report is empty, check profiler permissions, trace coverage,
archive settings and the loaded operator library. A compiled target alone
cannot establish which kernels ran.

## Run two ranks on one node

Use the same MPI stack for the launcher, LAMMPS, plugin and SDK. Keep
the default communication settings at export and the default brick
communicator in LAMMPS. Assign one GPU per rank. For this example both
ranks must see the same two assigned GPUs in the same order.

```sh
export OMP_NUM_THREADS=1
mpiexec -n 2 lmp -k on g 2 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk2 \
    -log kk2.log -in in.check > kk2.screen 2>&1 &&
grep -E 'load model from|MPI tasks|pair deepmd|kokkos_device' kk2.screen &&
DEVICE=cuda:0 python check_water.py water-gpu.pt2 kk2
```

Verify a single two-task simulation and one model load on each logical GPU
0 and 1. For a scheduler that exposes one distinct device per rank, use
`-k on g 1` instead. Both ranks then report GPU 0. Compare the visible GPU
UUIDs inside each task using the site's rank-tagged launcher, and verify
placement during a short run with
`nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv`. If two ranks
use the same physical GPU, fix the allocation or visibility before timing.

For host neighbors omit `-k`, `-sf` and `-pk`, and set `-var style deepmd`.
The CUDA package then uses the node-local rank modulo the number of
visible GPUs. Keep `gpu/aware off` for Kokkos MPI transfers through host
memory unless the MPI installation can pass CUDA device buffers directly.
Retest one frame after changing the rank layout, communication settings or
Newton flags. Check the atom count, total energy, per-ID forces and virial
against the single-rank reference.

## Resolve unsupported combinations

- A CUDA-enabled Kokkos host requires the matching CUDA Kokkos plugin.
  `deepmd/kk/host` cannot run this device path. On other execution spaces
  use the ordinary pair style with a compatible model runtime.
- For `deepmd/kk` ensembles, match cutoff, graph layout, edge precision and
  presence of long-range terms. Periodic long-range models need the compact
  canonical graph, recorded as `lower_input_kind=dpa_canonical`. Use
  `deepmd` when this condition fails.
- For `dpa4spin/kk` use LAMMPS 4 July 2026 or later, the SPIN package and
  compact canonical exports with matching cutoffs. Use single-precision
  DPA4 or compressed DPA4C without frame or atom parameters. See
  `dp skills read deepmd-interactions` for preparing moment vectors.
