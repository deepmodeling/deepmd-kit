# Install DeePMD-kit

Use a clean Python environment with Python 3.10 or newer. The examples
below target DeePMD-kit 4. For a checkout or a platform without a matching
wheel, follow [Install from source](../install/install-from-source.md).
An [AI agent](../install/install-with-agent.md) can also guide the installation.

## Install the Python interface with pip

```bash
python -m venv deepmd-env
. deepmd-env/bin/activate
python -m pip install --upgrade pip
python -m pip install 'deepmd-kit[torch]>=4,<5'
```

The `torch` extra installs PyTorch and the Python dependencies used for
training and inference. To select a CPU-only or CUDA-specific PyTorch
wheel, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/)
for your platform. Install a PyTorch version compatible with the selected
DeePMD-kit package.

With [uv](https://docs.astral.sh/uv/), choose a CPU build explicitly.

```bash
uv pip install --torch-backend=cpu 'deepmd-kit[torch]>=4,<5'
```

For a GPU installation, check that the driver supports the selected CUDA
runtime. Compiling a model for GPU deployment may also require a matching
[CUDA toolkit](../install/install-from-source.md#cuda-requirements-for-pytorch).

## Check the installation

Run these commands outside any source checkout.

```bash
dp --version
dp train -h
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

For a GPU job, verify that the last value is `True`. To test a complete
workflow, follow the [quick-start notebook](../getting-started/quick_start.ipynb).

## Install simulation tools

For wheels that include the LAMMPS plugin and the i-PI driver, add the
corresponding extras to install the applications.

```bash
python -m pip install 'deepmd-kit[torch,lmp,ipi]>=4,<5'
```

If an application needs separate NVIDIA runtime libraries, choose the
`cu12` or `cu13` extra matching its CUDA installation. Install only one
CUDA runtime family in the environment.

For a custom MPI or Kokkos build, see [Install LAMMPS](../install/install-lammps.md).
For the i-PI server and DeePMD-kit client, see [Install i-PI](../install/install-ipi.md).
