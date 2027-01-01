# Diagnose installation problems

Run these checks in the job environment, including the container or
scheduler allocation. Start outside the checkout. Keep the first
complete error and change one condition at a time. Repeat the failing
calculation to verify a fix.

## The command and import disagree

```sh
command -v dp
dp --version
python -m deepmd --version
python -m pip check
python -m pip show deepmd-kit torch
python -c 'import sys, deepmd; print(sys.executable, sys.version, deepmd.__file__)'
```

On PowerShell, use `Get-Command dp` for the first line. The interpreter
and `dp` should belong to the same environment. A wheel should import
from that environment. An editable installation imports Python from its
checkout and reads guides from the installation. Check activation,
`PATH`, `PYTHONPATH` and editable installs if the locations disagree.

## Check PyTorch and the native build

Run this Python code in the same interpreter. It shows the distribution
versions used by pip and the actual runtime build.

```python
from importlib.metadata import distribution

import torch

dist = distribution("deepmd-kit")
print(dist.version, distribution("torch").version)
print(torch.__file__, torch.__version__, torch.version.cuda)
print("C++ ABI", torch.compiled_with_cxx11_abi())
record = dist.locate_file("deepmd/lib/native.json")
if record.is_file():
    print(record, record.read_text(encoding="utf-8"))
```

A general installation has no native build record. For a native wheel,
check the build ID, PyTorch patch and local version suffix, CUDA and
C++ ABI against the selected runtime. For an SDK, inspect
`$SDK/share/deepmd/native.json`. A package version alone cannot establish
which shared library a running process loaded. Rebuild the client in a
fresh directory when switching SDKs. If an explicitly required kernel
is missing, check `dp skills read deepmd-install references/packages.md`
for a matching wheel or use `dp skills read deepmd-install references/source.md`
to compile it.

## Check the requested device, precision and threads

For a CPU test set `DEVICE=cpu`. To limit each process to one thread
for OpenMP and PyTorch intra-op and inter-op work, set the following
before starting Python.

```sh
export DEVICE=cpu OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
```

For a GPU test, use `export DEVICE=cuda:0` for the first visible GPU.
Check `CUDA_VISIBLE_DEVICES`, the assigned devices and the driver with
`nvidia-smi`. Test the requested dtype on the intended device. This
example uses single precision.

```python
import os

import torch

x = torch.ones(2, device=os.environ["DEVICE"], dtype=torch.float32)
print(x.device, x.dtype, x.sum().item())
if x.is_cuda:
    print(
        torch.cuda.get_device_name(x.device), torch.cuda.get_device_capability(x.device)
    )
    print(torch.cuda.get_arch_list())
```

Expect 2.0 on the selected device. This tests PyTorch access only.
Run the requested model and check the actual device, precision, outputs
and, for training, a successful update. To establish use of a specialized
kernel, trace the relevant step on the target GPU and compare the
executed operations with those required by the model. A wheel tag,
successful import or visible GPU alone cannot establish kernel execution.
For compilation errors also check the selected toolchain and headers.

## Confirm the libraries actually loaded

On glibc Linux, run this from a trained copy of the water example.
It creates a fresh directory for loader traces.

```sh
trace=$(mktemp -d)
LD_DEBUG=libs LD_DEBUG_OUTPUT="$trace/loader" \
    dp test -m model.ckpt-2.pt -s datasets/water/tiny
grep -E 'calling init: .*(libdeepmd|libtorch|libmpi|dpplugin)' "$trace"/loader.*
```

Inspect initialized paths. Search attempts can include many unused
files. A general Python calculation need not load `libdeepmd`.
For a native failure, run `ldd "$SDK/lib/libdeepmd.so"` and check for
missing dependencies or libraries from another installation. Compare
with `dp skills read deepmd-install references/native.md`.

For LAMMPS, trace the actual executable with the same plugin and input.
Check the loaded plugin, SDK, LibTorch and, in MPI jobs, the MPI runtime.
Use the same MPI implementation for the launcher, host and plugin.
If styles are missing, check the host's PLUGIN package, the plugin load
path and the first error from explicit loading. If a style loads but the
program fails, verify the `.pt2` device, precision, layout and requested
outputs. See `dp skills read deepmd-install references/lammps.md`.
