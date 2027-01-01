# Runtime environment variables

Set these variables in the shell or job script before starting the process.
For compiler and toolkit selection, see [Build from source](/skills/deepmd-install/references/source.md).

## Select devices and CPU threads

:::{envvar} DEVICE

By default, Python uses a visible CUDA device when available and the CPU
otherwise. Set `DEVICE=cpu` to select the CPU or `DEVICE=cuda` to require CUDA.

The default CUDA index is `LOCAL_RANK` in a distributed job and 0 otherwise.
Set `DEVICE=cuda:1`, for example, to select the second visible GPU.
An explicit Python argument such as `device="cuda"` uses PyTorch's current
CUDA device independently of `LOCAL_RANK` and `DEVICE`.
An unavailable device or an out-of-range index raises an error.
A compiled `.pt2` file requires its target device.

Apple Silicon defaults to CPU. To request PyTorch MPS, set `DEVICE=mps`
or pass `device="mps"` to `infer.open_session`. Both select `mps:0`.
Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset before starting Python so
unsupported operations fail on the requested device.

MPS requires a compatible PyTorch build, model state, operations and
derivatives. It cannot store float64 tensors. `DP_INTERFACE_PREC=low`
selects float32 inputs and leaves model weights and frame reductions
unchanged. Use CPU for training, periodic neighbor wrapping, total energies
and their derivatives. Deployment targets are CPU and CUDA. MPS execution
has not been verified on hardware.
:::

Use `CUDA_VISIBLE_DEVICES` to limit the devices
visible to each job. `OMP_NUM_THREADS` sets the OpenMP thread count.
Allocate threads per process when sharing a node. See
[CPU threads and distributed jobs](troubleshooting/processes-and-threads.md).

The `dp` and `dpa-adapt` compute commands apply the following PyTorch
thread settings. Importing the Python library leaves the host thread pools
unchanged. In a Python application, configure them with
`torch.set_num_threads` and `torch.set_num_interop_threads` before starting work.

:::{envvar} DP_INTRA_OP_PARALLELISM_THREADS

Set the number of CPU threads for work within a PyTorch operator.
The default `0` keeps the PyTorch setting.
:::

:::{envvar} DP_INTER_OP_PARALLELISM_THREADS

Set the number of CPU threads for independent PyTorch operators.
The default `0` keeps the PyTorch setting. Set this before the host
application initializes its thread pool.
:::

## Limit memory use

Adjust the budget for the stage that exceeds available memory. Each
budget applies to a single process. A single frame must still fit.

To choose the process-wide CUDA allocator policy, set `PYTORCH_ALLOC_CONF`
before importing PyTorch or DeePMD-kit. Outside recognized MPI launches,
DeePMD-kit sets `PYTORCH_ALLOC_CONF=expandable_segments:True` if both
`PYTORCH_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` are unset.

:::{envvar} DP_INFER_BATCH_SIZE

Set the initial inference budget in atoms, equal to the number of frames
times the atoms per frame for a uniform system. The default starts at
1024 atoms. Automatic sizing can grow successful batches on GPUs. A
positive value disables growth. Recoverable GPU memory errors can still
reduce a batch to one frame. This also applies to full validation.

For density predictions, each grid point in the current block counts as
one additional atom per frame. When points can be evaluated independently,
lower `DP_INFER_BATCH_SIZE` to reduce the initial point block for one frame.
:::

:::{envvar} DP_TEST_CHUNK_ATOMS

Set the host-side chunk budget for `dp test` and full validation.
The default is `1000000`.
A frame counts by its largest extent in atoms, grid points or Cartesian
Hessian entries. For a system of `N` atoms the full Hessian contributes
`(3N)²` entries.
:::

:::{envvar} DP_NEIGHBOR_STAT_BATCH_SIZE

Set the maximum number of frames per neighbor-statistics calculation.
Use a positive integer, default `8`. Smaller batches reduce temporary
distance storage. This limit changes neither the training batch size
nor the frames selected for statistics. Each LMDB source contributes
a fixed sample of up to 2,000 retained frames. Reported extrema may
miss unusually dense structures or short contacts. Check those frames
separately.
:::

:::{envvar} DP_LMDB_NUM_WORKERS

Set the number of LMDB reader processes per training rank. The default
accounts for CPU affinity and local rank count, with limits of 32 per
rank and approximately 64 per node. Set `0` or `1` for synchronous reads.
Small batches with fewer frames than workers also run synchronously.
Keep the database unchanged while training jobs read it.
:::

:::{envvar} DP_NODE_TILE

Set the maximum number of nodes per tile for supported inference
readouts. The default is `131072`. Smaller tiles can reduce temporary
memory use. Set `0` to process the entire node dimension at once.
:::

:::{envvar} DP_ACT_INFER

Set `1` to recompute DPA4 activations during eager prediction or validation,
trading additional computation for less memory. This option is off by
default. Compiled validation and frozen programs use their own schedules.
:::

## Choose precision and acceleration

:::{envvar} DP_INTERFACE_PREC

Use `high` (default) for a float64 Python model interface or `low` for
float32. An empty value selects `high`. Total energy uses float64 in either case. See
[model precision](model/selection/precision.md) for individual components.
:::

The optional CUDA, Triton, CuTe and cuTile kernels described below
target NVIDIA GPUs. Use {envvar}`DEVICE` to select the device independently
of these settings.

### Training

:::{envvar} DP_CUDA_TRAIN

The default `0` disables optional CUDA training kernels. Level `1` enables
supported operators. Level `2` also permits a whole-model kernel when it
covers the requested outputs and derivatives. Built-in models use the
same operators at levels `1` and `2`.
:::

:::{envvar} DP_TRITON_TRAIN

Set `1` to allow supported Triton training operators. The default is `0`.
Training and inference kernels have separate controls.
:::

:::{envvar} DP_TUNE_TRAIN

For compiled training, the default `0` favors shorter compilation.
Level `1` compiles a C++ wrapper for the training graph. Level `2` also
benchmarks matrix multiplication implementations. Include compilation
time when comparing short jobs.
:::

### Validation and prediction

The following precision settings apply to independent inference and default
to `0`. Training uses `validating.tf32_infer` and `validating.amp_infer` for
sampled validation, full validation and checkpoint selection.

:::{envvar} DP_TF32_INFER

Choose the PyTorch float32 matrix multiplication precision before
opening a source `.pt` checkpoint for independent CUDA inference.
Values `0`, `1` and `2` select `highest`, `high` and `medium`.
Setting `validating.tf32_infer` to true selects level `1` for validation.
CPU evaluation retains the host's precision.

Python uses `highest` for CUDA deployment code generation and direct
`.pt2` execution regardless of this variable. Both operations disable
the caller's autocast for the target device. PyTorch's matrix multiplication
setting affects the whole process. DeePMD-kit restores the host setting
after the last active evaluation. Use separate processes to isolate
unrelated PyTorch work or run different levels simultaneously.
:::

:::{envvar} DP_AMP_INFER

Set `1` to allow bfloat16 automatic mixed precision for supported
evaluation operations. This corresponds to `validating.amp_infer`.
:::

Select inference kernels before opening the checkpoint or
[freezing a model](freeze/freeze.md). A compiled artifact retains the
choices made during export.

:::{envvar} DP_CUDA_INFER

For eager GPU inference, `0` (default) disables optional CUDA kernels,
`1` enables individual operators and `2` allows additional fused
operations, including whole-model energy, force and virial evaluation
for eligible models.

When freezing for CUDA, an unset `DP_CUDA_INFER` defaults to `2`.
Explicit levels apply to both bounded and full neighborhoods. The
level permits implementations. Inspect the executed kernels to
determine which ran, and the package entries to see what was exported.
:::

:::{envvar} DP_TRITON_INFER

For GPU inference, `0` disables Triton operators, `1` allows general
kernels and `2` adds shape-specific kernels. Level `3` also permits
compensated float16 matrix products on supported DPA4 shapes with
float32 activations and weights. The default is `0` for both eager
inference and freezing.
:::

For DPA4 eager inference, `DP_CUTE_INFER=1` selects CuTe and
`DP_CUTILE_INFER=1` selects cuTile. Both are off by default. Select
at most one of Triton, CuTe and cuTile. To change where cuTile stores
generated kernels, set `DP_CUTILE_CACHE_DIR` to a writable directory.

Compensated products require each operand to fit the float16 range
(absolute value at most 65,504). Triton level `3` divides activations
and their gradients by 16 before conversion and leaves weights unscaled.
cuTile uses unscaled operands. Check energies, forces and virials on
representative structures against Triton level `2` before deployment.
Use level `2` if the range is uncertain or the results are nonfinite.

:::{envvar} DP_FUSION_SIZE

Set a positive integer to limit how many operations the compiler can
fuse into a kernel. The default is `8`. Set it before [compiling training
or validation](train/execution.md#compile-training) or freezing
a `.pt2` package. Standalone `.pt` evaluation and loading an existing
package do not read this setting.
:::

## Load native libraries

Use the [SDK runtime](/skills/deepmd-simulation/references/sdk.md#model-runtime) with the
matching LibTorch installation. Confirm the resolved library paths
inside the job environment. For LAMMPS, follow
[plugin discovery](/skills/deepmd-install/references/lammps.md#load-the-pair-styles)
to load the pair styles.

## Diagnose execution

:::{envvar} TORCH_CPP_LOG_LEVEL

Select the minimum severity of PyTorch C++ messages. Choose `INFO`,
`WARNING`, `ERROR` or `FATAL`. The PyTorch execution layer defaults to
`ERROR` when imported. Importing `deepmd` alone leaves this setting
unchanged. Set this before importing PyTorch to
include lower-severity messages. Python warnings and exceptions are
independent.
:::
