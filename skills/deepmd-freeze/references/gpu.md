# Freeze DPA4C Nano for one NVIDIA GPU

Start in the water example directory after the CPU restart described in
`dp skills read deepmd-train`. Use the original `model.ckpt-2.pt`. You
need PyTorch with NVIDIA CUDA support, DeePMD-kit CUDA operators, a
compatible GPU and a C++ compiler. For installation checks read
`dp skills read deepmd-install`.

## Select the physical GPU

Inspect your allocation and the GPU identifiers before starting Python
or `dp`. Run the export, Python checks and single-GPU simulation in the
same shell.

```sh
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
```

If the scheduler already exposes one GPU, preserve its visibility mask.
On a workstation, use the UUID of the GPU you selected. For example, to
use the card listed as index 2 by `nvidia-smi`, run the following command
after confirming it is available.

```sh
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"
```

A single visible GPU has process index 0. Set `DEVICE` to override any
earlier `DEVICE=cpu`. When several GPUs are visible, `cuda:N` uses index
N within the visible set. An unindexed `DEVICE=cuda` uses `LOCAL_RANK`
or 0 if unset. For example, if the scheduler exposes two devices and
you are using the second, set `DEVICE=cuda:1` instead of `cuda:0` below.
Use the selected index in the compilation log and profiler checks.

```sh
export DEVICE=cuda:0
python - <<'PY'
import os
import torch

assert torch.version.cuda and torch.version.hip is None
gpu = torch.cuda.get_device_properties(os.environ["DEVICE"])
print(torch.__version__, torch.version.cuda, gpu.name, gpu.uuid)
PY
```

Match the UUID to the selected card before continuing. PyTorch may
omit the `GPU-` prefix. ROCm also uses the PyTorch device name `cuda`,
so the check requires the NVIDIA build explicitly.

## Choose precision and export

Run the following commands from `water/`. During export, check the
process ID and GPU UUID from a second terminal using
`nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid --format=csv`.

```sh
export DP_INTERFACE_PREC=high DP_TF32_INFER=0 DP_AMP_INFER=0
export DP_CUDA_INFER=2 DP_TRITON_INFER=0
dp show model.ckpt-2.pt type-map descriptor fitting-net --json
dp freeze -c model.ckpt-2.pt --compress -o water-gpu.pt2 &&
dp test -m water-gpu.pt2 -s datasets/water/tiny -n 1
```

Check for O then H, a `float32` DPA4C descriptor and a `float32` energy
network. The high-precision interface defaults to double precision for
coordinates. Network weights retain their recorded precision.
The inference settings request the highest float32 matrix multiplication
precision and disable automatic mixed precision. CUDA level 2 allows
fused evaluation for eligible models. Leave the neighborhood and MPI
options at their defaults.

Check for a successful export, a compilation message naming the selected device,
and one tested frame. Expect about 0.29 eV/atom energy RMSE and 0.89
eV/Å force RMSE. If compilation fails or the expected route is missing,
verify the installed libraries and the model constraints in
`dp skills read deepmd-freeze references/compression.md`.

## Compare a frame and trace the prediction

Use the first periodic frame in the same shell as the export. The
checkpoint supplies the reference values. The profiler records only
the prediction from the reloaded package. GPU tracing needs PyTorch
with CUDA profiling support and permission to collect device events.

```sh
python - <<'PY'
import os
from pathlib import Path

import numpy as np
import torch
from deepmd.infer import DeepPot
from torch.profiler import ProfilerActivity, profile

device = torch.device(os.environ["DEVICE"])
torch.cuda.set_device(device)
data = Path("datasets/water/tiny")
xyz = np.load(data / "set.000/coord.npy")[:1]
box = np.load(data / "set.000/box.npy")[:1]
types = np.loadtxt(data / "type.raw", dtype=int)

with DeepPot("model.ckpt-2.pt", device=device) as source:
    reference = source.eval(xyz, box, types, atomic=True)

with DeepPot("water-gpu.pt2", device=device) as model:
    meta = model.metadata
    print(model.session.device, meta["program_layout"]["device"])
    print(meta["lower_input_kind"], meta.get("canonical_evaluator"))
    print(meta["graph_edge_dtype"], meta["do_atomic_virial"])
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        actual = model.eval(xyz, box, types, atomic=True)
        torch.cuda.synchronize()

for name, a, b, atol in zip(
    ("energy", "force", "virial", "atom_energy", "atom_virial"),
    actual, reference, (1e-4, 1e-5, 1e-4, 1e-5, 1e-5), strict=True
):
    print(name, a.dtype, abs(a - b).max())
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=False)

for event in trace.events():
    if "dpa4c" in event.name.lower():
        print(event.device_type, event.device_index, event.name[:85])
PY
```

Check each result independently.

- The selected device matches `DEVICE`. The compiled target is `cuda`.
  A `.pt2` fixes the device type. It does not reserve a physical card.
  Passing an explicit device to `DeepPot` rejects an incompatible
  compiled target. Rebuild for a different target.
- Expect `dpa_canonical dpa4c` for this compressed Nano package,
  `float32` edge vectors and `True` for per-atom virial support.
  A generic `graph` evaluator can be valid for other configurations.
- Check the trace for `deepmd::dpa4c_canonical_compress_energy_force`
  and CUDA entries on the selected device for `deepmd_dpa4c::forward_kernel`
  and `deepmd_dpa4c::edge_backward_kernel`. The operator may be listed
  as a CPU event because the host launches the kernels. Missing device
  events leave the GPU path unverified. Check profiler permissions and
  CUDA profiling library availability before drawing a conclusion.
- The printed errors are maximum absolute component differences in eV
  for energies and virials and eV/Å for forces. The tolerances apply
  to this example. Per-atom virials can be `float32` even when the total
  virial is `float64`. For other models compare total virials first.
  Check individual contributions only for the same atomic partition.

Keep the checkpoint, the export command, settings and logs with the
archive. Validate on representative frames and repeat the checks after
changing hardware, software or precision. For a LAMMPS single point use
`dp skills read lammps-deepmd` to prepare the input and
`dp skills read lammps-deepmd references/gpu.md` to run it.

## Adapt the settings for DPA4 or DPA4.5

Omit `--compress`. For NVIDIA `.pt2` export, `DP_CUDA_INFER` and
`DP_TRITON_INFER` both default to 2 for these descriptors. If you used
the DPA4C example above, set `DP_TRITON_INFER=2` explicitly before
freezing. Level 3 allows compensated float16 products on supported
shapes. Keep TF32 and mixed precision disabled for the reference check.
Rebuild to change compiled settings. Verify the requested path and force
errors before adopting a different precision policy.
