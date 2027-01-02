# Choose a wheel and prepare an offline installation

Start in a fresh environment on the target platform. For a disconnected
machine, use a staging machine with the same operating system, processor,
Python version and device requirements. Keep separate directories for
each target. A wheel contains the installation guides under
`deepmd/_skills/deepmd-install/`, readable as ZIP members before installation.

## Select one distribution

All variants install `deepmd-kit`, import as `deepmd` and provide `dp`.
Use one complete wheel per environment. In the table, V is the public
version of a release. Check the actual files and SHA-256 digests for
that release before downloading.

| Build             | Where to look                                                           | Requirements                                                           |
| ----------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| V, general Python | [PyPI](https://pypi.org/project/deepmd-kit/)                            | Python ≥3.13, PyTorch ≥2.13 and \<2.15                                 |
| V+cu130, NVIDIA   | [Project releases](https://github.com/deepmodeling/deepmd-kit/releases) | Linux x86-64, standard CPython 3.13, PyTorch `2.13.0+cu130`, CUDA 13.0 |
| V+cu126, NVIDIA   | [Project releases](https://github.com/deepmodeling/deepmd-kit/releases) | Linux x86-64, standard CPython 3.13, PyTorch `2.13.0+cu126`, CUDA 12.6 |

Use the general build for ordinary PyTorch calculations on Linux x86-64.
On Windows x64, the scope is CPU training and prediction. On macOS use
Apple Silicon with the default CPU device. An explicit `DEVICE=mps`
requests PyTorch MPS for compatible source calculations only. Use CPU
for training and energy prediction. Both require float64 operations
even with `DP_INTERFACE_PREC=low`. MPS execution has not been verified
on hardware. For Linux ARM64, use the source
instructions and verify the availability of every dependency. A pure
Python wheel tag describes DeePMD-kit alone. PyTorch and other compiled
dependencies determine the processor instruction and system library
requirements. Test on the oldest processor that will run your job.

The general wheel can run PyTorch tensor operations on CUDA devices
with CUDA PyTorch. Choose an NVIDIA wheel when you need DeePMD-kit's
specialized CUDA kernels. Prefer CUDA 13.0 when supported by the GPU
and driver. Check the GPU model and driver with `nvidia-smi` on the
compute node. For a V100, the CUDA 12.6 route requires `sm_70` support
in both PyTorch and DeePMD-kit. The v4 combination has not been
verified on a V100.

## Install a specific wheel

For an NVIDIA target, take the exact DeePMD-kit wheel from the release
and the matching PyTorch wheel from its corresponding index. The command
below downloads only PyTorch for CUDA 13.0. For CUDA 12.6 replace both
occurrences of `cu130` with `cu126`. Start with a fresh `selected/`
directory containing only your DeePMD-kit wheel.

```sh
python -m pip download --no-deps --only-binary=:all: -d selected \
    --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0+cu130'
python -m pip hash selected/*.whl
```

Check both hashes against the chosen releases. In an existing environment,
first inspect the installed versions as described in
`dp skills read deepmd-install references/diagnostics.md`. Preview pip's
plan, including transitive dependencies, before applying it.

```sh
python -m pip install --dry-run selected/*.whl
```

If pip would change a required build, keep that environment intact and
start with a fresh one. Use explicit wheel paths for both packages. A
constraint such as `==V` can also match a local version suffix.

```sh
python -m pip install selected/*.whl &&
python -m pip check &&
python -m deepmd --version
```

The same procedure works with a supplied general wheel as the only file
in `selected/`. To use a particular CPU or GPU build of PyTorch, place
that wheel alongside it. On Linux x86-64 with CPython 3.13 and
PyTorch `2.14.1+cu130`, the general wheel built from source has been
checked with the CPU water training and prediction example. CUDA
execution and other 2.14.x combinations require separate verification.

Installing precompiled kernels requires no local CUDA compiler.
First-use code generation,
compiled training and freezing may require a compiler and development
headers on the machine performing those operations.

## Install without network access

On a connected staging machine, put the chosen wheel and any required
PyTorch wheel in `selected/`. Verify their release hashes first. Use a
fresh directory for the full set of wheels and a trusted package index
for the remaining dependencies.

```sh
python -m pip download --only-binary=:all: -d wheels selected/*.whl
```

Use the matching pinned `requirements.txt` if one was supplied.
Otherwise, record the exact files you verified. The hashes you create
locally check subsequent transfers. They cannot establish the original
source of a file.

```python
import hashlib
from pathlib import Path

with Path("requirements.txt").open("x", encoding="utf-8") as requirements:
    for wheel in sorted(Path("wheels").glob("*.whl")):
        name, version, _ = wheel.name.split("-", 2)
        with wheel.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"{name}=={version} --hash=sha256:{digest}", file=requirements)
```

Check that the list contains only exact version pins and hashes,
including direct and transitive dependencies. Exclude remote URLs,
index directives and editable paths. Verify it on the staging machine
without using installed packages.

```sh
python -m pip install --dry-run --ignore-installed --no-index \
    --find-links ./wheels --only-binary=:all: --require-hashes -r requirements.txt
```

Transfer `wheels/`, the trusted `requirements.txt`, the model and a
reference input and prediction. In a fresh target environment run

```sh
python -m pip install --no-index --find-links ./wheels \
    --only-binary=:all: --require-hashes -r requirements.txt &&
python -m pip check &&
python -m deepmd --version
```

Run `dp skills read deepmd-install` and complete the water check in a new
working directory. Compare a prediction using the transferred model,
frame, atom mapping, output requests, device and precision. For NVIDIA,
also check driver visibility and actual kernel execution with
`dp skills read deepmd-install references/diagnostics.md`.

## Build a local container

Use the same Linux x86-64 Python 3.13 installation files. With the base
image already available, set `OFFLINE` to the absolute directory
containing `wheels/` and `requirements.txt`. From the source checkout run

```sh
docker build --network=none -f tools/docker/Dockerfile -t deepmd-local "$OFFLINE" &&
docker run --rm --network=none deepmd-local dp skills list
```

Mount a writable work directory at `/work` to keep results. For GPU
jobs, the host supplies the driver and container runtime. Pass
`--gpus all` within the assigned allocation and verify the calculation
inside the container. The project supplies the recipe for local builds.
