# Locate the first failing installation check

Keep the first complete error, including any earlier loader exception.
Repeat the smallest failing operation in the actual job environment
after changing one condition. Record the package and device used and
which checks succeeded.

## The CLI and import disagree

```bash
command -v dp
dp --version
python --version
python -m pip --version
python -m pip show deepmd-kit torch
python -c 'import sys, deepmd; print(sys.executable, sys.prefix, deepmd.__file__)'
```

Check the versions in `dp skills read deepmd-install`. Compare the executable,
installation prefix and import location. A wheel should import from the
selected environment. An editable install points into its source
directory. If paths disagree, check shell activation,
`PATH`, `PYTHONPATH` and editable installs before reinstalling. Repeat
outside a checkout. For a missing wheel or incomplete mirror see
`dp skills read deepmd-install references/packages.md`.

## The requested device is unavailable

Test PyTorch separately. Change `cpu` to the intended device, for example
`cuda:0`, in the job shell.

```bash
export DEVICE=cpu
python - <<'PY'
import os
import torch

print(torch.__version__, torch.__file__)
print("CUDA", torch.version.cuda, "HIP", torch.version.hip)
print("Visible GPUs", torch.cuda.device_count())
x = torch.ones(2, device=os.environ["DEVICE"])
print(x.device, x.sum().item())
if x.is_cuda:
    print(torch.cuda.get_device_name(x.device))
PY
```

Expect 2.0 on the requested device. For NVIDIA look for a CUDA version,
for AMD a HIP version. If the build matches but the count is zero,
check the driver, job allocation, container device access and
`CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`. The index counts from
zero among visible devices. Check `Computing Device` during training,
then verify operator registration below.

If GPU computation works but export cannot find `cuda.h`, verify the
local toolkit and headers visible to the compiler. Compare
`"$CUDA_HOME/bin/nvcc" --version` with `torch.version.cuda` and check that
the compiler targets the intended GPU architecture.

## Verify native operators and CUDA registration

Inspect the installed build, compare its PyTorch release and Linux C++
standard library ABI flag with the running package, and query actual
PyTorch dispatcher registration for CUDA custom operators.

```bash
python - <<'PY'
from deepmd.build_info import GLOBAL_CONFIG, SHARED_LIB_DIR
import torch

print("Directory", SHARED_LIB_DIR)
for key in (
    "dp_variant", "pt_device", "enable_pytorch", "cuda_version",
    "pt_version", "pt_cxx11_abi_flag", "lammps_version"
):
    print(key, GLOBAL_CONFIG.get(key))
print("PyTorch", torch.__version__, torch.__file__, int(torch.compiled_with_cxx11_abi()))

from deepmd.execution.runtime.cxx_op import ENABLE_CUSTOMIZED_OP, has_op

print("Operators loaded", ENABLE_CUSTOMIZED_OP)
for op in (
    "dpa4c_canonical_compress",
    "dpa4c_canonical_compress_energy_force",
    "dpa4c_canonical_compress_long_range_energy_force",
):
    print(op, "CUDA", has_op(op, "cuda", allow_composite=False))
PY
```

If `enable_pytorch` is 0 or `ENABLE_CUSTOMIZED_OP` is `False`, install a
wheel with native operators or rebuild with `DP_ENABLE_PYTORCH=1`. See
`dp skills read deepmd-install references/packages.md`.

Distinguish three capabilities.

- **PyTorch GPU support:** `torch.version.cuda` (or `torch.version.hip`)
  and a GPU tensor test check only ordinary PyTorch execution.
- **SDK device libraries (`dp_variant`):** identifies whether standalone
  SDK numerical libraries were compiled with CUDA or ROCm support. A
  wheel can report `dp_variant: cuda` and a `cuda_version` while linking
  `libdeepmd_op_pt.so` against a CPU-only LibTorch (`pt_device: cpu`), as
  default Linux x86-64 release wheels do.
- **Registered PyTorch CUDA operators (`pt_device` and `has_op`):**
  compressed DPA4C CUDA operators are compiled into `libdeepmd_op_pt.so`
  only when built with `DP_VARIANT=cuda` against a matching CUDA PyTorch.
  Installing a GPU PyTorch wheel after installing a `pt_device: cpu`
  wheel cannot supply operators that were omitted at build time.
  `has_op(..., "cuda", allow_composite=False)` checks the live PyTorch
  `CUDA` dispatch key directly (even on a login node without a visible
  GPU). If any required operator prints `False`, rebuild against the
  matching GPU PyTorch with `DP_VARIANT=cuda`. To confirm execution, use
  `dp skills read deepmd-freeze references/gpu.md`.

Compare the PyTorch release before any local suffix such as `+cu130` and
check the ABI flag (`pt_cxx11_abi_flag`). A version or ABI mismatch calls
for a compatible wheel or a rebuild against the active PyTorch. When the
versions and ABI agree but loading `libdeepmd_op_pt.so` fails, inspect
the first unresolved library or symbol.

On Linux, check dependencies with the active PyTorch libraries available.
On macOS use `otool -L` on the installed library.

```bash
dp_lib=$(python -c 'from deepmd.build_info import SHARED_LIB_DIR; print(SHARED_LIB_DIR)')
torch_lib=$(python -c 'import torch; print(torch.__path__[0] + "/lib")')
LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$dp_lib/libdeepmd_op_pt.so"
```

On Linux, release wheels preload MPICH from the Python package. If only
`ldd` reports a missing MPI library, check the library loaded by the
Python process before changing the environment.

A missing dependency such as `libmpi.so.40` can prevent even
single-process training in a locally built MPI wheel. Python dependency
checks cannot detect this. Load the same MPI environment used at build
time, or select a build for the site's MPI. The `mpi` extra supplies
Python bindings. It cannot replace a missing native MPI library.

For example, if the local build used Open MPI, check its active compiler
wrapper. For a single reported library directory, expose it in the job
shell and repeat the failing command.

```bash
command -v mpicxx
mpicxx --showme:libdirs
```

Set `mpi_lib` to the verified library directory, then run

```bash
export LD_LIBRARY_PATH="$mpi_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If the wheel declares MPICH as a dependency, use the matching MPICH
installation and launcher. Mixing MPI implementations within a process
can cause symbol errors or failures when ranks communicate.

## Confirm the libraries actually loaded

For a Linux system with glibc, trace one prediction from the copied
`water/` directory after training. Use a fresh directory for traces.

```bash
trace=$(mktemp -d)
LD_DEBUG=libs LD_DEBUG_OUTPUT="$trace/loader" \
    dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
grep -E 'calling init: .*(libdeepmd|libtorch|libmpi|dpplugin)' "$trace"/loader.*
```

Read the initialized paths. Library search attempts alone do not show
which file loaded. If an unexpected SDK or PyTorch installation appears,
check the launcher and job library paths and restart with a consistent
set of libraries.

For an MPI simulation, compare `command -v mpiexec`, `mpiexec --version`
and the loaded `libmpi` with the host build. If mpi4py is used, also run
`python -c 'from mpi4py import MPI; print(MPI.Get_library_version())'`.
For LAMMPS, trace `lmp -in deployment/lammps/in.lammps` after preparing
`model.pt2` and look for the plugin, model runtime and operator library
in the same trace. To check the libraries for the actual job, follow
`dp skills read lammps-deepmd references/model-deployment.md`.
If the pair style loads but opening the model fails,
check the same archive in Python on its target device and inspect the
runtime dependencies with `dp skills read deepmd-install references/native.md`.
