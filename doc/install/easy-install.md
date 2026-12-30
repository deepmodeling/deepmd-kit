# Install the Python package

The standard package includes the PyTorch dependencies for training,
evaluation and freezing. It also installs the supported neighbor-search
libraries for your platform and Python version. For an unreleased revision
or a custom build, [install from source](install-from-source.md).

## Install a released wheel

Use Python 3.10 or later. In a POSIX shell, create a fresh environment.
The version constraint selects a 4.x release when one is available for
your platform.

```bash
python -m venv deepmd-env
. deepmd-env/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

To choose a specific CPU or GPU build of PyTorch, use the
[PyTorch installer](https://pytorch.org/get-started/locally/) before
installing DeePMD-kit. The selected wheel must support that PyTorch
release. If no wheel matches, [build against your PyTorch installation](install-from-source.md#install-the-python-interface).

## Check the installation

Run the following outside the source tree.

```bash
dp --version
python -c 'import deepmd, torch; print(deepmd.__file__, torch.__version__)'
python -c 'import torch; print(torch.version.cuda, torch.version.hip, torch.cuda.is_available())'
```

Check the package path and version. For GPU execution the final value
should be `True` on the compute node. This check reports PyTorch device
access. To verify a real training step and a prediction, run the
[water quick start](../getting-started/quick_start.rst). It uses the
example included in the installed package.

## Install simulation tools

The full NVALCHEMI Toolkit is available with the `nvalchemi` extra.
The `lmp` and `ipi` extras install the corresponding applications. The
DeePMD-kit wheel must also contain the LAMMPS plugin or the `dp_ipi`
client. Check the instructions for the application you intend to run.

- [LAMMPS](install-lammps.md) covers the plugin, built-in pair styles and MPI.
- [i-PI](install-ipi.md) covers the socket client and server.

For installations that require separate NVIDIA runtime libraries, use
one of the `cu13` or `cu12` extras matching the build. Compiling a model
for CUDA deployment can also require a [local toolkit](install-from-source.md#cuda-requirements-for-pytorch).
