# Freeze DPA4C Nano for one NVIDIA GPU

Start in `water/` with `datasets/water/tiny/` and the DPA4C Nano
checkpoint `model.ckpt-2.pt`. If either is missing, follow the first
training run in `dp skills read deepmd-train`. Use the versions listed in
`dp skills read deepmd-install`, a CUDA-enabled build of PyTorch,
DeePMD-kit CUDA operators, a compatible GPU and a C++ compiler.
For CUDA 13 builds and the CUDA 12 requirements for a V100, see
`dp skills read deepmd-install references/packages.md`. For library and
device checks read `dp skills read deepmd-install references/diagnostics.md`.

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
from deepmd.build_info import GLOBAL_CONFIG
from deepmd.execution.runtime.cxx_op import ENABLE_CUSTOMIZED_OP, has_op

assert torch.version.cuda and torch.version.hip is None
gpu = torch.cuda.get_device_properties(os.environ["DEVICE"])
print(torch.__version__, torch.version.cuda, gpu.name, gpu.uuid)
print("dp_variant", GLOBAL_CONFIG.get("dp_variant"), "pt_device", GLOBAL_CONFIG.get("pt_device"))
print(
    "dpa4c CUDA ops",
    ENABLE_CUSTOMIZED_OP,
    has_op("dpa4c_canonical_compress_energy_force", "cuda", allow_composite=False),
)
PY
```

Match the UUID to the selected card before continuing. PyTorch may
omit the `GPU-` prefix. ROCm also uses the PyTorch device name `cuda`,
so the check requires the NVIDIA build explicitly. Confirm that
`dpa4c CUDA ops` prints `True True`—ordinary GPU PyTorch and
`dp_variant: cuda` alone do not prove compressed DPA4C CUDA operators
are registered. If `False`, inspect and rebuild against the matching GPU
PyTorch with `DP_VARIANT=cuda` as in
`dp skills read deepmd-install references/diagnostics.md` and
`dp skills read deepmd-install references/packages.md`.

## Choose precision and export

Use a fresh output name in `water/`. During export, check the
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

On the first compressed export, DeePMD-kit can spend several minutes
timing fitting kernels on the selected GPU without printing progress.
Check the process and GPU activity before restarting the command.

Check for a successful export, a compilation message naming the selected
device and one tested frame. Compare the errors to the training-label
RMSE in `quickstart/README.md` under “Check the checkpoint”. For compilation
errors or an unexpected execution path, check the installed libraries and
`dp skills read deepmd-freeze references/compression.md`.

## Compare the checkpoint and package on one frame

Start Python in the same shell. An explicit device selects the visible
GPU and rejects a package compiled for a different device type. Each
`.pt2` is compiled for a device type and can run on compatible GPUs.

```python
import os
from pathlib import Path

import numpy as np
import torch
from deepmd.infer import DeepPot

device = torch.device(os.environ["DEVICE"])
torch.cuda.set_device(device)
data = Path("datasets/water/tiny")
xyz = np.load(data / "set.000/coord.npy")[:1]
box = np.load(data / "set.000/box.npy")[:1]
types = np.loadtxt(data / "type.raw", dtype=int)
elements = (data / "type_map.raw").read_text().split()

with DeepPot("model.ckpt-2.pt", device=device) as source:
    assert source.get_type_map() == elements == ["O", "H"]
    reference = source.eval(xyz, box, types, atomic=True)

with DeepPot("water-gpu.pt2", device=device) as model:
    assert model.get_type_map() == elements
    actual = model.eval(xyz, box, types, atomic=True)

checks = [
    ("energy", "eV", 1e-4),
    ("force", "eV/Å", 1e-5),
    ("virial", "eV", 1e-4),
    ("atom_energy", "eV", 1e-5),
    ("atom_virial", "eV", 1e-5),
]
for (name, unit, atol), a, b in zip(checks, actual, reference, strict=True):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    print(name, a.dtype, b.dtype, abs(a - b).max(), unit)
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=False, err_msg=name)
```

Each line shows the package and checkpoint dtypes and the largest
absolute component error. The tolerances apply to this water example.
Per-atom virials can be `float32` even when the total is `float64`.
For other models compare total virials first. Check individual
contributions only for the same atomic partition.

Keep the checkpoint, export command, settings and logs with the archive.
Validate representative frames again after changing hardware, software
or precision. To check LAMMPS in the same shell, follow
`dp skills read lammps-deepmd` and then
`dp skills read lammps-deepmd references/gpu.md`.

## Optional execution diagnostics

Continue in the same Python session. To check the recorded target and
layout without profiling, run

```python
with DeepPot("water-gpu.pt2", device=device) as model:
    meta = model.metadata
    print(model.session.device, meta["program_layout"]["device"])
    print(meta["lower_input_kind"], meta.get("canonical_evaluator"))
    print(meta.get("canonical_has_long_range"), meta["graph_edge_dtype"])
    print("atomic virial", meta["do_atomic_virial"])
```

Check the selected device against `DEVICE` and the compiled target against
`cuda`. For compressed Nano expect `dpa_canonical dpa4c`, no long-range
term, `float32` edge vectors and support for atomic virials. Edge precision
is independent of the returned array dtypes. For a compact long-range
package expect `dpa_canonical` and `canonical_has_long_range=True`.
A generic `graph` layout can be valid for other configurations.

Numerical agreement and the recorded layout cannot identify the kernels
that ran. If PyTorch supports CUDA profiling and the job has permission
to collect device events, trace a prediction from the reloaded package.

```python
from torch.profiler import ProfilerActivity, profile

with DeepPot("water-gpu.pt2", device=device) as model:
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        model.eval(xyz, box, types, atomic=True)
        torch.cuda.synchronize(device)

for event in trace.events():
    if "dpa4c" in event.name.lower() or "latent_charge_sum" in event.name:
        print(event.device_type, event.device_index, event.name)
```

For Nano, look for `deepmd::dpa4c_canonical_compress_energy_force` and
CUDA events such as `deepmd_dpa4c::forward_kernel` and
`deepmd_dpa4c::edge_backward_kernel` on the selected device. A CPU operator
event can record a host launch. Only device events confirm GPU execution.
Names vary by build. The event filter is specific to DPA4C.
Remove it for other models. For long-range DPA4C look for
`deepmd::dpa4c_canonical_compress_long_range_energy_force` or a separate
`deepmd::latent_charge_sum` and the associated CUDA events. If CUDA
events are missing, check profiler permissions and CUDA profiling
libraries. A single prediction does not establish CUDA graph replay.

## Adapt the settings for DPA4 or DPA4.5

Omit `--compress`. For NVIDIA `.pt2` export, `DP_CUDA_INFER` and
`DP_TRITON_INFER` both default to 2 for these descriptors. If you used
the DPA4C example above, set `DP_TRITON_INFER=2` explicitly before
freezing. Only `DP_TRITON_INFER=3` permits compensated float16 products
on supported DPA4 shapes. Keep `DP_CUDA_INFER=2`. Leave TF32 and mixed
precision disabled for the reference check.
Rebuild to change compiled settings. Verify the requested path and force
errors before adopting a different precision policy.
