# Runtime environment variables

Set these variables in the shell or job script before starting the process.
For compiler and toolkit selection, see [Build from source](install/install-from-source.md).

## Select devices and CPU threads

:::{envvar} DEVICE

By default, Python uses a visible GPU when available and the CPU otherwise.
Set `DEVICE=cpu` to select the CPU or `DEVICE=cuda` to require a GPU.
PyTorch uses the name `cuda` for both CUDA and ROCm devices.

The default GPU index is `LOCAL_RANK` in a distributed job and 0 otherwise.
Set `DEVICE=cuda:1`, for example, to select the second visible GPU.
An unavailable device or an out-of-range index raises an error.
A compiled `.pt2` file requires its target device.
:::

Use `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` to limit the devices
visible to each job. `OMP_NUM_THREADS` sets the OpenMP thread count.
Allocate threads per process when sharing a node. See
[CPU threads and distributed jobs](troubleshooting/howtoset_num_nodes.md).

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
one additional atom per frame. If one frame exceeds device memory,
reduce `grid_batch_size`.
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
kernels. The default is `131072`. Smaller tiles can reduce temporary
memory use. Set `0` to process the entire node dimension at once.
:::

:::{envvar} DP_ACT_INFER

Set `1` to recompute DPA4 activations during eager prediction or validation,
trading additional computation for less memory. This option is off by
default. Compiled validation and frozen programs use their own schedules.
:::

:::{envvar} DP_CPU_MALLOC_RETAIN

On systems using glibc, the native PyTorch operators allow large CPU
memory blocks to remain available for reuse. Set `0` before loading the
library to keep the host allocator settings. The policy affects the
whole process, including a simulator that loads the operators.
:::

## Choose precision and acceleration

:::{envvar} DP_INTERFACE_PREC

Use `high` (default) for a float64 Python model interface or `low` for
float32. Total energy uses float64 in either case. See
[model precision](model/selection/precision.md) for individual components.
:::

The optional CUDA, Triton, CuTe and cuTile kernels described below
target NVIDIA GPUs. Use {envvar}`DEVICE` to select the device independently
of these settings.

### Training

:::{envvar} DP_CUDA_TRAIN

The default `0` disables optional CUDA training kernels. Level `1` enables
individual operators. Level `2` also allows whole-model execution when
the descriptor provides a training engine that supports the requested
outputs and derivatives. For built-in models, levels `1` and `2` enable
the same operators.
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

The following precision settings override their `validating` options
during training. Both default to `0`. Compare predictions at the precision
required by your application before changing a production run.

:::{envvar} DP_TF32_INFER

Set the precision of float32 matrix multiplications controlled by
PyTorch on the GPU. CPU evaluation uses the host process's precision.
Values `0`, `1` and `2` select `highest`, `high` and `medium`.
Setting `validating.tf32_infer` to true selects level `1`. Choose the
level before opening a `.pt` checkpoint or a `.pte` program. For a
compiled `.pt2` package, choose the level before freezing. Generated kernels
retain the selected precision. External BLAS calls still use the host
process's setting. PyTorch applies this setting process-wide, including
CPU and GPU operations. Evaluations at a common precision can overlap.
Use separate processes to run different levels simultaneously or isolate
other PyTorch work from this setting.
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

On NVIDIA GPUs, full-neighborhood exports use level `2` even if you set
a lower value. This includes combinations containing DPA4C. A `.pt2`
export with DPA4 or DPA4.5 and no DPA4C honors explicit settings and
defaults both `DP_CUDA_INFER` and {envvar}`DP_TRITON_INFER` to `2`.
Bounded-neighborhood `.pt2` exports default to level `1`.
:::

:::{envvar} DP_TRITON_INFER

For GPU inference, `0` disables Triton operators, `1` allows general
kernels and `2` adds shape-specific kernels. Level `3` also permits
compensated float16 matrix products on supported DPA4 shapes with
float32 activations and weights. Eager inference defaults to `0`.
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
or validation](train/training-advanced.md#compile-training) or freezing
a `.pt2` package. Standalone `.pt` evaluation and loading an existing
package do not read this setting.
:::

## Load native libraries

These settings apply to C and C++ clients, including
[LAMMPS](third-party/lammps-command.md). Separate path entries with
`:` on Unix and `;` on Windows.

:::{envvar} DP_BACKEND_PLUGIN_PATH

List directories containing the model runtime (`libdeepmd_runtime.so`
on Linux). The SDK searches them before the directory containing
`libdeepmd_cc` and the system library path. See
[model runtime](inference/cxx.md#model-runtime).
:::

:::{envvar} DP_PLUGIN_PATH

List the full filenames of additional operator libraries. To load the
LAMMPS pair styles, use [LAMMPS plugin discovery](install/install-lammps.md#load-the-pair-styles).
:::

## Diagnose execution

:::{envvar} TORCH_CPP_LOG_LEVEL

Select the minimum severity of PyTorch C++ messages. Choose `INFO`,
`WARNING`, `ERROR` or `FATAL`. The PyTorch execution layer defaults to
`ERROR` when imported. Importing `deepmd` or running a NumPy prediction
alone leaves this setting unchanged. Set this before importing PyTorch to
include lower-severity messages. Python warnings and exceptions are
independent.
:::

:::{envvar} DP_PROFILER

Set a writable filename prefix to log supported CUDA inference events,
including graph capture, replay and communication. Each process appends
records to `<prefix>.<host>.<pid>.gpu<device>.log`. Leave the variable
unset to disable profiling.
:::
