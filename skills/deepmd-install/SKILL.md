---
name: deepmd-install
description: Install DeePMD-kit from a release or source checkout and verify Python training, NumPy model evaluation, the native SDK or LAMMPS on the requested device.
---

# Install DeePMD-kit

Identify the requested release or commit, target environment, device and interface. Check the operating system, architecture and Python version. Use the selected interpreter for both installation and verification. Keep an existing environment intact when the request concerns a separate installation.

Read [the matching installation instructions](references/official-docs.md) before choosing package versions, accelerator dependencies or CMake options. Prefer local documentation at the requested commit. When using a package mirror or an offline wheel collection, check the version and platform tags of every required package.

## Python training and inference

Use Python 3.10 or newer within the supported range for the selected release. Choose a PyTorch distribution compatible with the target device and driver. Verify the release supplies the `torch` extra. In the target environment, install the release, pinning its exact package version when requested.

```bash
python -m pip install 'deepmd-kit[torch]'
```

For a specific source revision, record its identity and install from its root.

```bash
git rev-parse HEAD
python -m pip install '.[torch]'
```

The native PyTorch operators are enabled by default in a source build. Check the supported PyTorch versions for the intended training, compilation or export path. For a CUDA or ROCm build, select the matching toolkit and set `DP_VARIANT=cuda` or `DP_VARIANT=rocm` in the installation command. Add optional packages such as `lmp` or `ipi` only for the interfaces being installed.

## NumPy reference installation

For configuration checks and NumPy reference calculations without PyTorch, install from source with native operators disabled.

```bash
DP_ENABLE_PYTORCH=0 python -m pip install .
```

Check the CLI and load a portable `.dp` model when one is available. Training and compiled deployment require the PyTorch installation.

## Native SDK and LAMMPS

Use `doc/install/install-from-source.md` from the chosen source to build the SDK into a dedicated prefix. Keep source, build and install directories distinct. A client can link to the C interface without linking directly against PyTorch. To run a compiled model, verify that the matching runtime and its dependencies are installed and loadable.

For LAMMPS, follow `doc/install/install-lammps.md` from the same revision. Match the plugin and executable versions, MPI libraries and accelerator settings. Confirm the exact pair style in the executable or loaded plugins. Test a real model with `run 0` and the intended process count before dynamics.

## Verify the target

Run from outside the checkout. Check the package path, version, command location and dependencies.

```bash
python -c "import sys, deepmd; print(sys.executable, sys.prefix, deepmd.__version__, deepmd.__file__)"
python -m pip check
command -v dp
dp --version
dp skills list
dp doc-train-input --out-type json_schema > schema.json
```

For training or compiled inference, run a tensor operation on the requested device. Replace `cpu` with the intended PyTorch device for an accelerator installation.

```python
import torch

x = torch.ones(2, device="cpu")
print(torch.__version__, x.device, x.sum().item())
```

Check the requested operation with a matching artifact, for example `dp test -m model.pt -s system -n 1`. For C or C++, compile and run a client against the installed prefix. For a container, perform these checks inside the selected image. Report the observed paths, device, version and successful interfaces. Use the [failure guide](references/failure-modes.md) if a check fails.
