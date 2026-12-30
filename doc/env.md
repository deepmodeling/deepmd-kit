# Runtime environment variables

> [!NOTE]
> For build-time environment variables, see [Install from source code](./install/install-from-source.md).

## All interfaces

:::{envvar} DP_INTER_OP_PARALLELISM_THREADS

**Default**: `0`

Set the number of CPU threads PyTorch uses to run independent operators.
Leave this at `0` to keep the PyTorch setting.
See [How to control the parallelism of a job](./troubleshooting/howtoset_num_nodes.md).
:::

:::{envvar} DP_INTRA_OP_PARALLELISM_THREADS

**Default**: `0`

Set the number of CPU threads used within a PyTorch operator.
Leave this at `0` to keep the PyTorch setting.
:::

## Environment variables of dependencies

- If OpenMP is used, [OpenMP environment variables](https://www.openmp.org/spec-html/5.0/openmpch6.html) can be used to control OpenMP threads, such as [`OMP_NUM_THREADS`](https://www.openmp.org/spec-html/5.0/openmpse50.html#x289-20540006.2).
- If CUDA is used, [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-environment-variables) can be used to control CUDA devices, such as `CUDA_VISIBLE_DEVICES`.
- If ROCm is used, [ROCm environment variables](https://rocm.docs.amd.com/en/latest/conceptual/gpu-isolation.html#environment-variables) can be used to control ROCm devices.
- [PyTorch environment variables](https://pytorch.org/docs/stable/torch_environment_variables.html) control logging, memory allocation and device behavior.

## Python interface only

:::{envvar} TORCH_CPP_LOG_LEVEL

**Choices**: `INFO`, `WARNING`, `ERROR`, `FATAL`; **Default**: `ERROR`

Minimum severity of PyTorch C++ log messages. The model runtime sets
this default before importing PyTorch, suppressing recoverable CUDA allocator
retry warnings and other C++ INFO/WARNING messages. C++ errors, Python warnings,
DeePMD-kit logs, and out-of-memory exceptions retain their usual behavior.
An explicitly set value takes precedence. PyTorch reads this setting during
initialization. If your program imports PyTorch first, set this variable
before starting Python.
:::

:::{envvar} DP_INTERFACE_PREC

**Choices**: `high`, `low`; **Default**: `high`

Use double (`high`) or single (`low`) precision for the model interface.
See [model precision](./model/precision.md) for component-level settings.
:::

:::{envvar} DP_CUDA_TRAIN

**Choices**: `0`, `1`, `2`. **Default**: `0`

Select CUDA training acceleration for `dp train`.

- `0` disables the optional CUDA training operators.
- `1` enables individual CUDA operators for supported configurations.
- `2` also allows whole-model execution when an implementation supports
  the task's outputs and derivatives. The built-in models use the same
  operators at levels `1` and `2`.

See [CUDA training](train/training-advanced.md#cuda-training) for a DPA4.5
example and [mixed precision](train/training-advanced.md#mixed-precision)
for BF16 and FP16 settings.
:::

:::{envvar} DP_INFER_BATCH_SIZE

**Default**: `1024` on CPUs; automatically sized on GPUs

The inference batch size is the number of frames times the number of atoms per
frame. A positive value sets the initial atom budget and disables automatic
growth. An out-of-memory error can still reduce the batch to as few as one frame.

On GPUs, automatic sizing grows successful full batches when memory permits.
After an out-of-memory error, inference retries the same input at a smaller
batch size, preferring a size that has already succeeded. Repeated failures
increase the interval between attempts to grow again. Short final batches
do not trigger growth.

This setting applies to `dp test` and full validation. Feature extraction that
retries an entire input defers recovery probes until the evaluation succeeds.
:::

:::{envvar} DP_TEST_CHUNK_ATOMS

**Default**: `1000000`

Set the host-side work budget per `dp test` chunk. Each frame counts by its
largest field extent in atoms or Hessian entries. A Cartesian
Hessian for `N` atoms counts as `(3N)²` entries. Each chunk holds at least
one frame.
:::

:::{envvar} DP_NEIGHBOR_STAT_BATCH_SIZE

**Type**: positive integer; **Default**: `8`

Maximum number of frames per neighbor-statistics calculation in the NumPy and
PyTorch implementations. This is independent of the training `batch_size`.
All frames are included; per-batch minima and maxima are reduced over all sets.
PyTorch also uses `DP_INFER_BATCH_SIZE` and automatic
out-of-memory recovery, which may reduce the actual batch below this frame cap.

DPA4C energy-model training with `dp train` uses the PyTorch
statistics implementation on the selected device. CUDA is used when available,
unless `DEVICE=cpu` is set; the selected device is logged before statistics.

The cap bounds pair-distance intermediates, not disk loading: each `set.*` is
still loaded completely into host memory. A single frame must fit in memory.
For periodic systems, image bounds are determined once from all cells in each
`set.*` and reused by every frame batch, including out-of-memory retries. Each
frame therefore uses the same image candidates as the original full-set
calculation. This preserves its statistics independently of the frame cap or
frame order within a set, apart from floating-point effects. Distances, cutoffs,
and precision settings are unchanged; results across devices are not guaranteed
to be bitwise equal.
:::

:::{envvar} DP_LMDB_NUM_WORKERS

**Type**: non-negative integer

**Default**: automatically selected from the process CPU affinity and the
number of local training ranks, with limits of 32 workers per rank and
approximately 64 workers per node

Number of worker processes used to read, decode, and assemble one LMDB batch
during training. Each process owns an independent read-only LMDB transaction.
The loader prefetches at most one batch while the current batch is consumed. Batches with
fewer frames than workers are decoded synchronously because process startup
and IPC cost more than their small decode workload.

Set this variable to `0` or `1` to use synchronous decoding. For multi-GPU
training, this value applies to each rank. Independent jobs do not share their
worker pools, so reduce it when the aggregate reader count across concurrent
jobs would overload the storage service. The LMDB dataset must remain immutable
while any job is reading it because readers intentionally disable LMDB locking.
:::

## Native interfaces

These settings apply to C and C++ clients, including [LAMMPS](./third-party/lammps-command.md).

:::{envvar} DP_PLUGIN_PATH

**Type**: List of paths, split by `:` on Unix and `;` on Windows

List of customized OP plugin libraries to load, such as `/path/to/plugin1.so:/path/to/plugin2.so` on Linux and `/path/to/plugin1.dll;/path/to/plugin2.dll` on Windows.
:::

:::{envvar} DP_BACKEND_PLUGIN_PATH

**Type**: List of directories, split by `:` on Unix and `;` on Windows

The native interfaces search these directories for the PyTorch runtime
library (`libdeepmd_runtime.so` on Linux) before checking the
directory containing `libdeepmd_cc` and the system library path.
Use {envvar}`DP_PLUGIN_PATH` for additional operator libraries.
:::

:::{envvar} DP_PROFILER

**Default**: unset (disabled)

Set an output filename prefix to log supported CUDA inference events,
including graph capture, replay and communication. Each process appends
records to `<prefix>.<host>.<pid>.gpu<device>.log`.

```bash
export DP_PROFILER=result
mpirun -np 2 lmp -in in.lammps
```

Use a writable directory and a short run to inspect events for each rank.
:::
