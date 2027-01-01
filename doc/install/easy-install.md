# Install the Python package

The standard package requires Python 3.13 or later and PyTorch 2.13.x or 2.14.x. It
includes the dependencies for training, evaluation and freezing and
installs the supported neighbor-search libraries for your platform.
For an unreleased revision or a custom build, [install from source](install-from-source.md).

## Install a released wheel

The release wheel targets Python 3.13 and PyTorch 2.13.0. For PyTorch
2.14.x or another Python version, check the platform dependencies and
[build from source](install-from-source.md#install-the-python-interface).
On Linux ARM64, use glibc 2.34 or later for the required Warp wheel.

For a disconnected machine, follow [Install without network access](#install-without-network-access).
Otherwise, create a fresh environment in a POSIX shell.

```bash
python3.13 -m venv deepmd-env
. deepmd-env/bin/activate
python -m pip install --upgrade pip
```

Pip selects a matching PyTorch version. If you need a specific CPU or
GPU build, install that [PyTorch build](https://pytorch.org/get-started/locally/)
first. Match the exact patch version used to compile the wheel.

The Linux x86-64 wheel supports GPU tensors with CUDA PyTorch.
For custom CUDA operators, including DPA4C compression and GPU neighbor
conversion for NVALCHEMI, [build from source](install-from-source.md#cuda-requirements-for-pytorch)
with matching CUDA PyTorch and toolkit versions. The release wheel
targets CUDA 13. For CUDA 12, build from source and use the `cu12` extra.

Install DeePMD-kit from the package index.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

For a supplied wheel, use `python -m pip install ./deepmd_kit-*.whl`
instead in a directory containing just that build. Pip still needs
its dependencies.

## Install without network access

On a connected machine matching the target platform, Python version and
device, follow “Prepare a disconnected installation” in
{download}`Choose packages <../../skills/deepmd-install/references/packages.md>`.
You can read the same guide before installation by opening the wheel
as a ZIP archive at `deepmd/_skills/deepmd-install/references/packages.md`.

Copy the verified `wheelhouse/` directory to the target. In a fresh
environment, install from that directory using the same version and
extras you collected.

```bash
python -m pip install --no-index --find-links wheelhouse --only-binary=:all: 'deepmd-kit>=4,<5'
python -m pip check
```

## Check the installation

Run the following outside the source tree.

```bash
python --version
dp --version
python -c 'import deepmd, torch; print(deepmd.__file__, torch.__version__)'
python -c 'import torch; print(torch.version.cuda, torch.version.hip, torch.cuda.is_available())'
```

Check the package path and version. For GPU execution the final value
should be `True` on the compute node. This check reports PyTorch device
access. Run the [water quick start](../getting-started/quick_start.rst)
to verify training and prediction. Its reference errors are for the CPU.

To check the first visible GPU, use `export DEVICE=cuda:0` in place of
`export DEVICE=cpu` before training. PyTorch uses `cuda` for both NVIDIA
CUDA and AMD ROCm. Check `Computing Device` and `Device Name` in the
training log, then run the checkpoint's `dp test` command in the same
shell. For compressed DPA4C on NVIDIA GPUs, verify CUDA operator support
with `dp skills read deepmd-install references/diagnostics.md`.

## Install simulation tools

The `lmp` and `ipi` extras install the corresponding applications. The
DeePMD-kit wheel must also contain the LAMMPS plugin or the `dp_ipi`
client. Check the instructions for the application you intend to run.

- [LAMMPS](install-lammps.md) covers the plugin, built-in pair styles and MPI.
- [i-PI](install-ipi.md) covers the socket client and server.
- For batched simulations, check the [NVALCHEMI platform and Python requirements](../third-party/nvalchemi.md) before installing the `nvalchemi` extra.

For installations that require separate NVIDIA runtime libraries, use
one of the `cu13` or `cu12` extras matching the build. Compiling a model
for CUDA deployment can also require a [local toolkit](install-from-source.md#cuda-requirements-for-pytorch).
