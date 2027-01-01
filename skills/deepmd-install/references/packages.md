# Choose packages for the target machine

Check the target before choosing files. A login node and a compute node
can differ in operating system libraries and GPU visibility. For supported
versions, see the installation guide in `deepmd-install/SKILL.md` or run
`dp skills read deepmd-install` after installation.

```bash
python -c 'import platform, sys; print(sys.version, platform.platform(), platform.machine())'
python -m pip --version
python -m pip debug --verbose
```

Match the wheel's Python, ABI and platform tags to a compatible tag in
the last output. The ABI is the binary interface the compiled libraries
expect. The filename alone does not establish the PyTorch or GPU build.

## Select PyTorch and optional dependencies

For an offline target, go to “Prepare a disconnected installation”.
For a specific CPU, NVIDIA CUDA or AMD ROCm build, install the selected
PyTorch wheel from a trusted distribution for that device and driver.
In a directory containing one such wheel, preview the DeePMD-kit install
against it.

```bash
python -m pip install ./torch-*.whl
python -m pip install --dry-run --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

If pip proposes replacing PyTorch, check the DeePMD-kit wheel's required
PyTorch patch release and device build. Choose a compatible pair or
build against the installed PyTorch. Keep dependency checks enabled.

For NVIDIA, choose CUDA 13 where the GPU, driver and PyTorch support it.
For a V100, use CUDA 12 with `sm_70` support in both PyTorch and the
DeePMD-kit extensions. Check the actual builds before installing.
The Linux x86-64 release wheel builds its PyTorch operators for CPU
(`pt_device: cpu`). CUDA PyTorch enables GPU tensors. For custom CUDA
operators, including compressed DPA4C and GPU neighbor conversion for
NVALCHEMI, build against CUDA PyTorch as shown below. Check support with
`dp skills read deepmd-install references/diagnostics.md`.
When the build requires separate NVIDIA runtime libraries, select the
matching `cu13` or `cu12` extra, never both. These packages cannot enable
GPU execution in a CPU-only PyTorch build. PyTorch uses the device name
`cuda` for both CUDA and ROCm.

Specify optional software in the same install or download request, for
example `'deepmd-kit[lmp]>=4,<5'`. Use `ipi` for the i-PI server, `mpi` for
mpi4py, `dpa-adapt` for DPA-ADAPT dependencies or `nvalchemi` for the full
NVALCHEMI Toolkit. DeePMD-kit requests the operators by default and
the full toolkit with this extra on Linux and Apple Silicon running
Python 3.13 or 3.14. On Linux ARM64 these operators require a Warp wheel
for glibc 2.34 or later. On later Python versions pip skips both packages.
When the preview shows the intended packages, repeat the install command
without `--dry-run`.

## Prepare a disconnected installation

On a connected machine with the same platform, Python and device
requirements, start with an empty directory. Use your configured index
or pass `--index-url` with the approved mirror URL. Use the same extras
and version constraint throughout. For custom wheels, pass their paths
as requirements to `pip download` so the collection includes those builds.
Check any published checksums before transferring the collection.

If no prebuilt wheel provides the required PyTorch and CUDA operator
support, first build a wheel in an environment with the matching target
PyTorch installed, using the compiler, `PYTORCH_ROOT` and
explicit `DP_VARIANT` settings in “Build for an existing PyTorch
installation” below. From the unpacked source distribution root, replace
the install command with `DP_VARIANT=cuda python -m pip wheel --no-deps -w dist .`
(omitting `DP_VARIANT=cuda` for CPU or using `DP_VARIANT=rocm` for ROCm).
For an offline build with no network access, pre-install the build
dependencies (`scikit-build-core>=1`, `packaging`, `cmake>=3.25.2`,
`setuptools-scm`, `hatch-fancy-pypi-readme>=23.2` and Ninja) and add
`--no-build-isolation`. Use that wheel as the supplied build below.

For a published wheel, collect and check the dependencies as follows.

```bash
python -m pip download --only-binary=:all: --dest wheelhouse 'deepmd-kit>=4,<5'
python -m pip install --dry-run --ignore-installed --no-index \
    --find-links wheelhouse --only-binary=:all: 'deepmd-kit>=4,<5'
```

The second command verifies that pip can resolve all dependencies using
only the collected wheels, even when the staging machine has PyTorch.
For a supplied build, replace the versioned requirement with the wheel
path in all three pip commands. Use the original path for the download
and the copy in `wheelhouse/` for both installs. Include any separate SDK,
matching MPI libraries and model files in the transfer.

Copy the directory to the target. In a fresh, activated environment,
run this from the directory containing `wheelhouse`.

```bash
python -m pip install --no-index --find-links wheelhouse --only-binary=:all: 'deepmd-kit>=4,<5'
python -m pip check
```

For an unavailable version, identify the first missing distribution.
Compare the index or mirror contents with the requested release, Python
range and supported tags. A timeout, proxy error or certificate error
requires checking network access and the site's proxy or CA configuration.
Use the approved offline collection when the compute node has no route
to the index. Keep credentials out of logs.

## Build for an existing PyTorch installation

When there is no compatible wheel, unpack the source distribution for the
requested version. For PyTorch extensions and the native model runtime,
use C++20 with MSVC or PyTorch 2.14. Other compilers can use C++17
with PyTorch 2.13.
For CUDA builds, `nvcc` must support the same standard. From the source
root, point the build at the installed PyTorch. This example builds CPU
operators.

```bash
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
python -m pip install .
```

For GPU operators, keep `PYTORCH_ROOT` pointing at the matching GPU
PyTorch installation and replace the install command. `DP_VARIANT`
defaults to `cpu` even when GPU PyTorch and CUDA are installed, so
NVIDIA operator builds must set `DP_VARIANT=cuda` explicitly. Building
with `DP_VARIANT=cuda` against a CPU-only PyTorch compiles SDK CUDA
numerical libraries without PyTorch CUDA custom operators such as
compressed DPA4C. For NVIDIA, set `CUDA_HOME` to the toolkit matching
`torch.version.cuda`. Check that PyTorch and the compiler support the
target GPU architecture. For a V100, confirm `sm_70` in the PyTorch
architecture list on the target and set `export CUDAARCHS=70` before
building the extensions.

```bash
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
"$CUDACXX" --version
python -c 'import torch; print(torch.version.cuda, torch.cuda.get_arch_list())'
DP_VARIANT=cuda python -m pip install .
```

When rebuilding offline from an unpacked source distribution without
network access, pass `--no-build-isolation --no-deps` with the matching
GPU PyTorch and build dependencies already installed in the active
environment, then verify `pt_device` and CUDA operator registration with
`dp skills read deepmd-install references/diagnostics.md`.

For ROCm, use the corresponding PyTorch build, set `ROCM_ROOT` to its
matching toolkit, check `torch.version.hip` and run
`DP_VARIANT=rocm python -m pip install .`. Keep the compiler toolkit
available for jobs that compile models for the accelerator.

If compilation runs out of memory, reduce `CMAKE_BUILD_PARALLEL_LEVEL`,
for example with `export CMAKE_BUILD_PARALLEL_LEVEL=2`.

For Python development, use `python -m pip install -e .` and rebuild
after native changes. When changing compilers or libraries, select a
fresh build directory, for example with `-Cbuild-dir=build/local-cpu`.

## Read a portable model with NumPy

For NumPy evaluation of portable `.dp` records, the standard package
suffices. Without a C++ compiler, `DP_ENABLE_PYTORCH=0 python -m pip install .`
omits native PyTorch operators while retaining Python runtime dependencies.
A deployment package calling those operators needs a build that provides
them. To check the reference reader, use a portable file named `model.dp`.

```bash
python -c 'from deepmd.dpmodel.serialization import load_dp_model; print(load_dp_model("model.dp").keys())'
```

This checks access to the model record. Use `dp skills read deepmd-python-inference`
for predictions.
