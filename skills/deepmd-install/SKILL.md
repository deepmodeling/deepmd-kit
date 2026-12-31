---
name: deepmd-install
description: Install DeePMD-kit online or offline, verify CPU or GPU execution, and diagnose Python, PyTorch, MPI, native library and simulator plugin failures.
license: LGPL-3.0-or-later
---

# Install DeePMD-kit and check a calculation

Choose the environment that will run the job. Check the Python version,
operating system, processor architecture and target device there. For a
container or batch job, repeat the checks inside the image or allocation.

## Choose the installation

Use Python 3.13 for the published wheels. A compiled wheel requires the
PyTorch patch release it was built with. Source builds support Python
3.13 or later with PyTorch 2.13.x or 2.14.x. The standard installation
includes PyTorch and the neighbor search packages for your platform.

The examples use Python 3.13. In a POSIX shell, start in an empty
directory and activate the environment for this job.

```bash
python3.13 -m venv deepmd-env
. deepmd-env/bin/activate
```

For a specific device build or an offline installation, follow
[Choose packages](references/packages.md) in this environment before
installing anything.

For a standard online installation from the configured index, run

```bash
python -m pip install --upgrade pip
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

Pin the version for a specific release. To install a supplied build,
replace the last command with `python -m pip install ./deepmd_kit-*.whl`
in a directory containing just the chosen wheel.

| Need                                                                               | Guide                                           | Read from an installed copy                               |
| ---------------------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------- |
| Device-specific wheels, mirrors, offline installation or source builds             | [Choose packages](references/packages.md)       | `dp skills read deepmd-install references/packages.md`    |
| C/C++ SDK, LAMMPS plugin, i-PI or MPI                                              | [Install native clients](references/native.md)  | `dp skills read deepmd-install references/native.md`      |
| Wrong package, missing GPU or CUDA operators, unresolved symbols or library errors | [Identify a failure](references/diagnostics.md) | `dp skills read deepmd-install references/diagnostics.md` |

## Verify Python and the selected device

Run outside the source tree. Expect the interpreter, package and `dp` to
belong to the same environment, matching versions, no broken requirements
and a list of offline guides.

```bash
command -v dp
python -m pip check
python - <<'PY'
import sys
import deepmd
import torch

print(sys.executable, sys.version)
print(deepmd.__file__, deepmd.__version__)
print(torch.__file__, torch.__version__)
PY
dp --version
dp skills list
```

Use a fresh working directory with no `water` entry. For a GPU check,
replace `cpu` with `cuda:0` for the first visible GPU, including on ROCm.
Keep the same setting for training and prediction. For a single CPU
thread per process, set `OMP_NUM_THREADS=1`,
`DP_INTRA_OP_PARALLELISM_THREADS=1` and
`DP_INTER_OP_PARALLELISM_THREADS=1` in the environment before starting
Python. The two `DP_` settings control parallelism within an operation
and across operations, respectively.

```bash
export DEVICE=cpu
dp skills example water &&
cd water &&
dp train quickstart/dpa4c.json &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check the computing device in the training log, two checkpoints and
finite errors on one 192-atom frame. Compare the CPU errors with the
table under “Check the checkpoint” in the bundled `quickstart/README.md`.
This checks execution on a training frame. Use independent data to assess
prediction accuracy.

Stay in the same `water/` directory to verify restart next with
**Resume from step 1** in `dp skills read deepmd-train` (and
`dp skills read deepmd-train references/restart.md` for recovery rules).
Back up `model.ckpt-2.pt`, `out.json` and `lcurve.out` first if you need
to preserve the uninterrupted run—replaying step 2 overwrites the first
two files and appends to `lcurve.out`.

For GPU installations, verify the device and required operators with
`dp skills read deepmd-install references/diagnostics.md`.
Continue with `dp skills read deepmd-freeze` for export and same-frame
comparison (compiling `.pt2` requires a C++ compiler). All packaged
guides and examples run offline through `dp skills` without a repository
checkout. Verify each requested simulator with a real model as well.
