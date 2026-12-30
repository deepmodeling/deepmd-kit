# Install the Python package

The standard package requires Python 3.13 or later and PyTorch 2.13.x or 2.14.x. It
includes the dependencies for training, evaluation and freezing and
installs the supported neighbor-search libraries for your platform.
For an unreleased revision or a custom build, [install from source](install-from-source.md).

## Install a released wheel

The release build targets Python 3.13 and PyTorch 2.13.0. In a POSIX
shell, create a fresh environment and install the matching wheel.

```bash
python3.13 -m venv deepmd-env
. deepmd-env/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

To select a CPU or GPU build of PyTorch, install the appropriate
[PyTorch build](https://pytorch.org/get-started/locally/) first. Match
the exact patch version used to compile the wheel. To use PyTorch 2.14.x
or another Python version, check that your platform has the required
dependencies and [build against your PyTorch installation](install-from-source.md#install-the-python-interface).

On Linux ARM64, use glibc 2.34 or later to install the required Warp wheel.

The Linux x86-64 wheel targets CUDA 13 for the core library. Its PyTorch
extension is built with CPU PyTorch. Installing CUDA PyTorch enables GPU
tensor operations. To use the fused NVIDIA kernels, including DPA4C
compression on GPU, [build from source](install-from-source.md#cuda-requirements-for-pytorch)
with matching CUDA PyTorch and toolkit versions. Use the same procedure
for CUDA 12 and install the `cu12` extra on systems with older drivers.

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
shell.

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
