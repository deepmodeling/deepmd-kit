# Reproduce a CI check

Start with the candidate SHA, workflow run and attempt. The
[validation workflow](https://github.com/deepmodeling/deepmd-kit/actions/workflows/ci.yml)
saves these together with the Git tree, selected consumers, test files and
required cases in `plan.json`. To inspect the selection locally, check out
the candidate and supply its base commit from the repository root.

```bash
python -m tools.ci.scheduling.plan HEAD~1 --output plan.json
```

An empty or unverifiable comparison selects the full checks available
to the event. A change confined to unbundled documentation runs a strict
Sphinx build and checks links. Changes to installation instructions,
examples, packaged guides and shared interfaces also exercise their
consumers. A DPA-ADAPT-only change builds the CLI reference and runs
the portable science, application and distributed checks.

Maintainers request accelerator checks in the upstream repository by
applying the `Test CUDA` label to a pull request. Request another run after
pushing changes. The CUDA request workflow and the merge queue use the
same planner. The request has its own result. The CI workflow always
reports Verify on ordinary pull requests and merge groups.
A manual request exercises both NVIDIA distributions. Documentation-only
merge groups can omit them. For a label event, verify the candidate SHA in
the plan. A successful CPU job gives no evidence about CUDA execution.

## Follow a distribution

Each invocation of `target.yml`
starts consumers from its own build. The portable wheel and the independent
CPU SDK both start from the checked source distribution. Each NVIDIA wheel
builds directly from the selected revision with its own matched compiler
and PyTorch build. Its SDK comes from the same native link. The source
builds for CPU operators and extended CUDA shapes use `development.yml`.
They share the wheel and scientific test actions with the release targets.
They never enter the approved file list.

The distribution checks and the Linux ARM64 source check use one thread
per CPU pool in each process. Set the same limits before reproducing a
job. DeePMD configures PyTorch's thread pools independently of OpenMP
and MKL.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
```

For a failed installation, download the matching package artifact, including
`artifact.json`, and compare its SHA-256 with the downloaded file. Inspect
the default installation's `requirements.txt` for the exact dependencies.
Compare the recorded system, machine, Python, Torch and installed version
for default and offline installations. The Linux ARM64 job reports the
source distribution it built and the architecture of its installation.
In a fresh environment with all of those wheels available locally, verify
the offline installation and run the installed water workflow.

```bash
python -m pip install --no-index --only-binary=:all: --find-links wheels \
    --require-hashes -r requirements.txt
python -m pip check
python -I tests/integration/packaging/wheel/check_water.py
```

The water check uses independent working directories for both model families.
It compares training and prediction from the presets and the explicit
inputs, checks the reported errors against the labeled frames and exercises
restart. Both installations use the first checkpoint and original frames
for prediction. On NVIDIA hardware, use the official wheel with the Torch
file from the matching build. To exercise periodic search, force training
and the prediction after one update, run the following command in the
default environment.

```bash
python -I tests/integration/packaging/wheel/check_cuda.py --work-dir cuda-check
```

Run the same command with `--offline` in the environment installed from
local files. Keep the working directory and the recorded weights. The
replay checks the driver, device architecture, Warp compilation and
actual launches. A separate environment checks that swapping the two
official Torch builds prevents registration.

## Reproduce a scientific test

Install the same wheel and test dependencies in a clean environment.
Use the same device, precision and process count as the job. For a single
failure, pass the full pytest node ID printed in the report. To repeat the
entire portable scientific suite, put the original plan and its matching
wheel in the checkout and select a fresh evidence directory.

```bash
export DEVICE=cpu
python -m tools.ci.testing.shards test --plan plan.json --target portable \
    --artifact dist/*.whl --suite scientific --output evidence
```

Use only one wheel in `dist/`. The collector checks the checkout, import
origins and installed bytes. It records the unfiltered cases and marker
selection before execution. Collection errors, skipped requirements and
expected failures prevent acceptance. Give a new ordinary test an explicit
device marker when execution depends on a particular build. Keep MPI,
distributed training and simulation hosts in their dedicated integration
directories.

The portable GPU compiler run requires each parameterized training case
listed in the plan. Each NVIDIA wheel must run the checks for its declared
kernels as well as the operator registration and preloaded SDK tests.
The coverage report combines the scientific suite with the application
or neighbor suite when selected. Other suites retain their own execution
reports.

Without comparable history the suite runs in one process. With
`--history history.json --slots 2`, the scheduler can split the work if
the predicted saving exceeds measured overhead and variation. Each file
stays together by default. Use `pytest.mark.shard_group` on independent
cases or a module of independent cases. Use `pytest.mark.shard_group("name")`
on a fixture parameter to keep its consumers together within the file.
Each worker verifies the complete selection in its files before running
its assigned cases.

To run a partition after a collection-only pass, use its one-based number
and original assignment. Each worker writes separately.

```bash
python -m tools.ci.testing.shards run --plan plan.json --target portable \
    --artifact dist/*.whl --suite scientific --assignment evidence/assignment.json \
    --shard 1 --output worker-1
```

The repository variables `CPU_TEST_SLOTS` and `GPU_TEST_SLOTS` give the
available scientific worker counts after reserving multi-device work.
The planner restores a single successful timing snapshot for the target
set. The scientific suites compare assignments on a common
timeline. A suite already running in place pays no additional queue time.
A single slot disables splitting while retaining all required jobs.

Use exclusive runner pools. The default GPU labels are `gpu` for one
device, `gpu-2` for NCCL and Kokkos, and `gpu-4` for MPI. Override the
multi-device labels with JSON arrays in `NCCL_RUNNERS` and
`MPI_GPU_RUNNERS`. Each runner must reserve all its devices together.

On a heterogeneous fleet, set the optional repository variables
`CU126_RUNNER_LABEL` and `CU130_RUNNER_LABEL` to one existing label
each. The plan appends that label to the target's one-, two- and
four-device selectors. Unset variables leave the selectors unchanged.
The wide CUDA build and the portable Inductor suite use the cu130
PyTorch wheel and follow the cu130 single-device selector.

The wide CUDA tests also compile cuTile kernels. Their GPU must support
both the cu130 build and Tile IR assembly (SM80, 86, 89, 90, 100 or 120).
If the cu130 pool includes SM75, set `CUDA_WIDE_RUNNER_LABEL` to an
additional label on compatible single-GPU runners. Only the wide tests
use this extra label. The workflow installs `cuda-tile` in the test
environment and the CUDA 13.3 compiler tools in a separate prefix.
Only the `tileiras` process uses that toolkit. Torch and the extension
retain their CUDA 13.0 runtime. Each shard reports the compiler package
versions and wheel hashes separately from the runtime dependencies.

Choose a pool whose devices match the target in
`tools/release/targets.toml`. For example, SM120 is listed for cu130
and absent from cu126. The single GPU that freezes a
LAMMPS program and both GPUs that run it with Kokkos must have the same
compute capability. The labels constrain placement without increasing
the shared scientific worker counts.

The summary matches check IDs within the run attempt. Ambiguous matches
disable timing updates. A missing creation time leaves the queue estimate
unavailable. Compare setup, queue time, slowest worker and total worker time
for the same hardware and tests before changing capacity.

## Check native programs and hosts

Run the CTest registration and execution check on a configured build
with tests enabled.

```bash
tools/ci/testing/check_ctest.sh build/native
```

For installed CPU tests, configure the standalone `tests/cpp` project
with `-DDEEPMD_TEST_PROGRAMS=<directory>` pointing at a fresh directory
containing the unpacked `api-` artifacts from the same attempt. Each CPU
model group has one independent freezing job. Pass `--programs` to the
registration check to require the frame, density, tensor, condition,
spin and exclusion cases. The CPU LAMMPS job reuses those programs and
merges four host-specific artifacts from the same attempt. The DPA-3
domain programs, lattice ensembles and compressed long-range models
each compile separately from the remaining host programs. Ordinary
pair styles use CPU programs. Each NVIDIA target produces one LAMMPS
artifact for Kokkos with CUDA programs from the same model definitions.
Each model group includes checksums for its
programs and numerical references. The producer records the declared
device, layout, boundary and outputs of each deployment entry.

For a client failure, compare the relocated SDK, loaded library and actual
deployment files. The SDK producer records its installation digest and
native build ID. Linux client jobs check the dynamic loader's initialization
records for each required executable or plugin and report the loaded
library digest. The C client, i-PI and the CPU LAMMPS migration test
use the same trained reference.
The four-rank C++ client, the CPU LAMMPS plugin and its two-rank
`lammps.submission` retry test load the same periodic pair program.
The loader checks both ranks of the retry test. The Kokkos migration
case uses a separate CUDA program. Multi-rank Kokkos simulations share
two GPUs on one host. The launcher passes MPICH's local rank to LAMMPS
when no recognized mapping is available.

The plugin builds against its matching host. The LAMMPS and
i-PI jobs use the same collection and execution checks as the scientific
suites. A missing migration case, a skipped test or an interrupted host
process fails the attempt. MPI checks compare the ordered collection
across all four ranks and require a separate GPU for each CUDA rank.
Inspect the root report and the three peer directories for individual
results. The summary counts each collective once.

The CUDA builder needs no device. In the development build, CTest
registration on the builder determines which executables run alongside
the matching installed wheel on a GPU. This includes `runtime.replay`
and `training.program`. Each NVIDIA SDK runs
the C API deviation checks on a GPU after installation, including stream
capture and results with invalid rows. For each Linux wheel, use the
checkpoint from its default installation to freeze a program on the
target device. Compare the SDK client's energy, forces and virial for
one water molecule with the CPU source prediction. The CUDA client
also checks delayed stream reads and caller-supplied output buffers.

## Verify a release

The release workflow in `publish.yml`
calls validation for a protected project tag matching `VERSION`. The global
check compares the selected jobs, source identity, original files, installation
and host evidence, test assignments and completed cases. Development builds
stay out of the approval list. After a failed validation, rerun the complete
attempt so every report refers to one batch.

Only the PyPI job receives the token permission to publish the source
distribution and portable wheel. Only the project release job can attach
the NVIDIA wheels. Each job rechecks remote files on every attempt and
uploads only missing originals. An existing name with different contents
stops publication. If an upload fails after its first file, retry the failed
publisher using the same qualified batch. The final checks download the
public copies and compare their hashes with the approved files.
