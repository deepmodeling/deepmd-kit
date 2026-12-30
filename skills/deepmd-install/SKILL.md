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

Use Python 3.10 or later with wheels for the selected platform. The
standard package includes PyTorch and the applicable neighbor search
dependencies for training, prediction and export. For a particular device
build, install a matching PyTorch wheel first and check the proposed
changes before installing DeePMD-kit.

In a POSIX shell, start in an empty directory. For a published 4.x wheel
on the configured package index, run

```bash
python -m venv deepmd-env
. deepmd-env/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

Use an exact version constraint for a requested release. For a supplied
build, replace the last command with `python -m pip install ./deepmd_kit-*.whl`
in a directory containing just the chosen wheel. If disconnected, skip
the pip upgrade and install from a complete local wheel collection.

| Need                                                                   | Guide                                           | Read from an installed copy                               |
| ---------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------- |
| Device-specific wheels, mirrors, offline installation or source builds | [Choose packages](references/packages.md)       | `dp skills read deepmd-install references/packages.md`    |
| C/C++ SDK, LAMMPS plugin, i-PI or MPI                                  | [Install native clients](references/native.md)  | `dp skills read deepmd-install references/native.md`      |
| Wrong package, missing GPU, unresolved symbols or library errors       | [Identify a failure](references/diagnostics.md) | `dp skills read deepmd-install references/diagnostics.md` |

## Verify Python and the selected device

Run outside the source tree. Expect the interpreter, package and `dp` to
belong to the same environment, matching versions, no broken requirements
and a list of offline guides.

```bash
command -v dp
python -m pip check
python -c 'import sys, deepmd; print(sys.executable, deepmd.__file__, deepmd.__version__)'
dp --version
dp skills list
```

Use a fresh working directory with no `water` entry. For a GPU check,
replace `cpu` with `cuda:0` for the first visible GPU, including on ROCm.
Keep the same setting for training and prediction.

```bash
export DEVICE=cpu
dp skills example water
cd water
dp train quickstart/dpa4c.json
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check the computing device in the training log, two checkpoints and
finite errors on one 192-atom frame. On CPU expect about 0.29 eV per atom
for the energy RMSE and 0.89 eV/Å for the force RMSE. This checks execution
on a training frame. Use independent data to assess prediction accuracy.

For restart and deployment checks, continue with `dp skills read deepmd-train`
and `dp skills read deepmd-freeze`. Compiling a `.pt2` package requires a
C++ compiler. Verify each requested simulator with a real model as well.
