---
name: deepmd-install
description: Install DeePMD-kit online or offline, train and check a water model, build the SDK and simulator clients, and diagnose device and library failures.
license: LGPL-3.0-or-later
---

# Install DeePMD-kit and check a calculation

Use the environment that will run the calculation. The general Python
package requires Python 3.13 or later and installs PyTorch 2.13.x or
2.14.x, dpdata and the platform dependencies for training and prediction.
Training and prediction with the general package require no compilation
of DeePMD-kit extensions.

Before installation, open the relevant file under
`skills/deepmd-install/references/` in the source distribution. In a
wheel, open the ZIP archive and look under
`deepmd/_skills/deepmd-install/references/`. Once installed, use the
same `dp` as your job to read these guides offline.

| Task                                                                     | Command                                                   |
| ------------------------------------------------------------------------ | --------------------------------------------------------- |
| Choose a CPU or NVIDIA wheel, prepare offline files or build a container | `dp skills read deepmd-install references/packages.md`    |
| Install from source, edit Python or build the SDK                        | `dp skills read deepmd-install references/source.md`      |
| Link a C or C++ application or build the i-PI client                     | `dp skills read deepmd-install references/native.md`      |
| Compile LAMMPS and its matching plugin                                   | `dp skills read deepmd-install references/lammps.md`      |
| Check versions, device, precision and loaded libraries                   | `dp skills read deepmd-install references/diagnostics.md` |
| Find the license, citations and acknowledgments                          | `dp skills read deepmd-install references/credits.md`     |

## Install the Python package

For a published general 4.x release, start in a new writable directory
outside any checkout. For a specific build, an existing PyTorch environment
or a disconnected machine, read `references/packages.md` before installing.

In a POSIX shell on Linux x86-64 or Apple Silicon, run

```sh
python3.13 -m venv deepmd-env &&
. deepmd-env/bin/activate &&
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5' &&
python -m pip check &&
dp --version &&
python -m deepmd --version &&
dp skills list
```

The two versions must agree. Check the installation paths and actual
PyTorch build in `references/diagnostics.md` if you have multiple copies.

## Verify training and prediction

Use a fresh parent directory with no `water` entry. Run all calculations
from the copied `water/` directory. The example writes checkpoints,
a learning curve and evaluation details there.

```sh
dp skills example water &&
cd water &&
export DEVICE=cpu &&
dp train quickstart/dpa4c.json &&
dp show model.ckpt-2.pt type-map &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details &&
python quickstart/check_predictions.py
```

Check for two updates in `lcurve.out`, two checkpoints and element order
O, H. The test covers both 192-atom frames. The script checks two energies
and 1,152 force components against separate Python predictions. See
`quickstart/README.md` for the expected results. These are training
frames without virial labels. Use independent data to assess accuracy.

## Windows x64 with PowerShell

Use a fresh PowerShell session and an empty writable directory for this
CPU installation and prediction check. Stop at the first failed command.

```powershell
$ErrorActionPreference = "Stop"
py -3.13 -m venv deepmd-env
if ($LASTEXITCODE) { throw "Environment creation failed" }
.\deepmd-env\Scripts\Activate.ps1
python -m pip install --only-binary=deepmd-kit "deepmd-kit>=4,<5"
if ($LASTEXITCODE) { throw "Installation failed" }
python -m pip check
if ($LASTEXITCODE) { throw "Dependency check failed" }
dp --version
if ($LASTEXITCODE) { throw "CLI check failed" }
python -m deepmd --version
if ($LASTEXITCODE) { throw "Python check failed" }
dp skills example water
if ($LASTEXITCODE) { throw "Example copy failed" }
Set-Location water
$env:DEVICE = "cpu"
dp train quickstart/dpa4c.json
if ($LASTEXITCODE) { throw "Training failed" }
dp show model.ckpt-2.pt type-map
if ($LASTEXITCODE) { throw "Type map check failed" }
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details
if ($LASTEXITCODE) { throw "Evaluation failed" }
python quickstart/check_predictions.py
if ($LASTEXITCODE) { throw "Prediction comparison failed" }
```
