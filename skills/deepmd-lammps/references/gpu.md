# Run a CUDA model with Kokkos neighbors

Use `dp skills read deepmd-freeze references/gpu.md` to freeze a compressed
DPA4C Nano model as `water-gpu.pt2`, check its recorded target and compare
it against the checkpoint. Work in `water/` with the bundled
`deployment/lammps/water/check.py`. Check the pair style, SDK and runtime
dependencies in the job environment with
`dp skills read deepmd-lammps references/model-deployment.md`.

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

Confirm the assigned UUIDs, elements O and H and an entry for
external candidates on CUDA. The host `deepmd` style takes a CPU
program. For CUDA, verify the Kokkos build of `lmp` and registration
of `deepmd/kk`. Set `DEVICE=cuda:0` for Python on the first visible
GPU. LAMMPS chooses a GPU through Kokkos.

## Check one rank

Run the compressed water example on one rank.

```sh
lmp -k on g 1 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk \
    -log kk.log -in deployment/lammps/water/in.lammps > kk.screen 2>&1
```

Check `kk.screen` for `pair deepmd/kk` and `kokkos_device`. To use the
second of two visible GPUs, set `-k on g 1 d 1` and `DEVICE=cuda:1`
for the Python comparison.

After a successful run, check the same model and frame in Python.

```sh
python -m deployment.lammps.water.check water-gpu.pt2 kk
```

## Run two ranks on one node

Verify the program has a CUDA domain entry for the requested outputs,
boundary conditions and exchanges. This example assumes a matching
MPI-enabled plugin and two allocated GPUs visible to both ranks in
the same order. Use `comm_style brick` and assign one GPU per rank.

```sh
export OMP_NUM_THREADS=1
mpiexec -n 2 lmp -k on g 2 -sf kk -pk kokkos gpu/aware off \
    -var style deepmd/kk -var model water-gpu.pt2 -var tag kk2 \
    -log kk2.log -in deployment/lammps/water/in.lammps > kk2.screen 2>&1 &&
DEVICE=cuda:0 python -m deployment.lammps.water.check water-gpu.pt2 kk2
```

Check `kk2.screen` for one two-rank run using `deepmd/kk`. If the
scheduler exposes a single distinct GPU per rank use `-k on g 1`.
Verify device placement with
`nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv`.
Compare atom counts, total energy, forces by atom ID and global
virial against the single-rank result. Repeat the check after
changing neighbor settings, communication or rank layout.

## Verify the execution path

Use a CUDA profiler when you need to identify the kernels executed
by the pair style. Profile a short run with the same input, devices,
plugin and MPI settings. Compare setup and steady-state costs
separately. An available kernel or an installed CUDA build alone
cannot establish that a call used it.
