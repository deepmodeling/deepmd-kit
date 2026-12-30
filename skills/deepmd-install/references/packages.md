# Choose packages for the target machine

Use a fresh Python environment for each incompatible runtime. Check the
target before choosing files. In particular, a login node and a compute
node can differ in operating system libraries and GPU visibility.

```bash
python -c 'import platform, sys; print(sys.version, platform.platform(), platform.machine())'
python -m pip --version
python -m pip debug --verbose
```

Match the wheel's Python, ABI and platform tags to a compatible tag in
the last output. The ABI is the binary interface the compiled libraries
expect. The filename alone does not establish the PyTorch or GPU build.

## Select PyTorch and optional dependencies

For a specific CPU, NVIDIA CUDA or AMD ROCm build, install the selected
PyTorch wheel from a trusted distribution for that device and driver.
In a directory containing one such wheel, preview the DeePMD-kit install
against it.

```bash
python -m pip install ./torch-*.whl
python -m pip install --dry-run --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
```

If pip proposes replacing PyTorch, check the DeePMD-kit wheel's required
PyTorch release. Choose a compatible pair or build against the installed
PyTorch. Keep dependency checks enabled. For compiled training, use
PyTorch 2.11.x, 2.12.x or 2.13.x. Compiled training on a periodic PME mesh
needs 2.13.x on CPU. Freezing the mesh graph into `.pt2` needs at least 2.12.

For NVIDIA, choose CUDA 13 where supported or a compatible CUDA 12 stack.
When the build requires separate NVIDIA runtime libraries, select the
matching `cu13` or `cu12` extra, never both. These packages cannot enable
GPU execution in a CPU-only PyTorch build. PyTorch uses the device name
`cuda` for both CUDA and ROCm.

Specify optional software in the same install or download request, for
example `'deepmd-kit[lmp]>=4,<5'`. Use `ipi` for the i-PI server, `mpi` for
mpi4py, `dpa-adapt` for DPA-ADAPT dependencies or `nvalchemi` for the full
NVALCHEMI Toolkit on supported systems. The toolkit and its operator
package have different roles. The base installation already requests
the operators on Linux and non-Intel macOS with Python 3.11–3.14.

## Prepare a disconnected installation

On a connected machine with the same platform, Python and device
requirements, start with an empty directory. Use your configured index
or pass `--index-url` with the approved mirror URL. Use the same extras
and version constraint throughout. For custom wheels, pass their paths
as requirements to `pip download` so the collection includes those builds.
Check any published checksums before transferring the collection.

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

When there is no compatible wheel, use the unpacked source distribution
for the requested version. From its root, with a compatible C++ compiler,
point the build at the installed PyTorch. This example builds CPU operators.

```bash
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
python -m pip install .
```

For GPU operators, keep `PYTORCH_ROOT` and replace the install command.
For NVIDIA, set `CUDA_HOME` to the toolkit matching `torch.version.cuda`.
Check that both PyTorch and the compiler support the target GPU architecture.

```bash
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
"$CUDACXX" --version
python -c 'import torch; print(torch.version.cuda, torch.cuda.get_arch_list())'
DP_VARIANT=cuda python -m pip install .
```

For ROCm, use the corresponding PyTorch build, set `ROCM_ROOT` to its
matching toolkit, check `torch.version.hip` and run
`DP_VARIANT=rocm python -m pip install .`. Keep the compiler toolkit
available for jobs that compile models for the accelerator.

For Python development use `python -m pip install -e .`. Rebuild after
native changes and select a fresh build directory when changing compilers
or libraries, for example with `-Cbuild-dir=build/local-cpu`. If a build
runs out of memory, reduce `CMAKE_BUILD_PARALLEL_LEVEL`. For an offline
target, build the wheel on the matching connected machine first with
`python -m pip wheel --no-deps -w dist .`, then collect its dependencies
with the download procedure above.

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
