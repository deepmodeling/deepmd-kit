# Freeze DPA4C Nano for one NVIDIA GPU

Start in `water/` with `datasets/water/tiny/` and the DPA4C Nano
checkpoint `model.ckpt-2.pt`. If either is missing, follow the first
training run in `dp skills read deepmd-train`. Use the versions listed in
`dp skills read deepmd-install`, a CUDA-enabled build of PyTorch,
DeePMD-kit CUDA operators, a compatible GPU and a C++ compiler.
For CUDA 13 builds and the CUDA 12 requirements for a V100, see
`dp skills read deepmd-install references/packages.md`.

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
omit the `GPU-` prefix. Check the actual libraries and device with
`dp skills read deepmd-install references/diagnostics.md`.

## Choose precision and export

Use an unused output filename. Keep precision settings fixed for
the source and the deployment comparison. From `water/`, run

```sh
export DP_INTERFACE_PREC=high DP_TF32_INFER=0 DP_AMP_INFER=0
dp show model.ckpt-2.pt type-map descriptor fitting-net --json &&
dp freeze -c model.ckpt-2.pt --compress -o water-gpu.pt2 &&
dp show water-gpu.pt2 deployment --json &&
dp test -m water-gpu.pt2 -s datasets/water/tiny
```

Check for the intended CUDA target, periodic boundary conditions and
the requested outputs. For DPA4 or DPA4.5, omit `--compress`. A
program can have distinct entries for whole frames and external
candidates. A successful whole-frame test alone cannot validate
a simulation client's neighbor or domain interface.

## Compare the same frames on the GPU

Read both models from the same directory. For this single-precision
water example check each force component
and the nine virial components, including off-diagonal terms.

```sh
python - <<'PY'
import os

import numpy as np
from deepmd import infer
from quickstart.check_predictions import predict, read_frame

device = os.environ["DEVICE"]
with (
    infer.open_session("model.ckpt-2.pt", device=device) as source,
    infer.open_session("water-gpu.pt2", device=device) as program,
):
    for i in range(2):
        frame = read_frame(i)
        reference = predict(source, frame, virial=True)
        actual = predict(program, frame, virial=True)
        for key in reference:
            delta = np.abs(actual[key] - reference[key])
            print(i, key, delta.max(), np.unravel_index(delta.argmax(), delta.shape))
PY
```

Read energy and virial differences in eV and force differences in eV/Å.
Compare with the precision required for the simulation. A discrepancy
can come from a different checkpoint, input state or neighbor coverage.
To separate interpolation error from other effects, freeze a second file
without `--compress` and repeat on identical inputs.

## Check a simulation

For CUDA Kokkos use `dp skills read deepmd-lammps references/gpu.md`.
Check a static frame before integrating. When measuring throughput,
separate first-load time and warm-up from repeated steps and compare
the same outputs at the same precision.
