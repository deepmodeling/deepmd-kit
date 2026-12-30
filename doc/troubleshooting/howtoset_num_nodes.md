# How to control the parallelism of a job

## Processes

Use [torchrun](https://pytorch.org/docs/stable/elastic/run.html) for
[distributed training](../train/parallel-training.md). For example, to run
two training processes on one node with two GPUs, launch one process per GPU.

```bash
torchrun --standalone --nproc-per-node=2 --no-python dp train input.json
```

Data parallelism divides work across processes. Compare throughput at the
same global batch size when tuning the number of processes.

For molecular dynamics, the simulation engine distributes atoms among MPI
ranks. Build [LAMMPS](../install/install-lammps.md) and the DeePMD-kit
plugin against the same MPI installation and use its launcher.

```bash
mpirun -np 2 lmp -in in.lammps
```

## CPU threads

Set these variables before starting the process.

- {envvar}`DP_INTER_OP_PARALLELISM_THREADS` controls how many threads PyTorch
  can use to run independent operators.
- {envvar}`DP_INTRA_OP_PARALLELISM_THREADS` controls threads within a PyTorch
  operator.
- `OMP_NUM_THREADS` controls OpenMP threads in CPU kernels and libraries
  built with OpenMP.

For example, start one CPU training process with four threads for each
parallel operator.

```bash
export OMP_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4
export DP_INTER_OP_PARALLELISM_THREADS=1
DEVICE=cpu dp train input.json
```

Allocate threads per process and leave room for data loading. Too many
threads competing for the same cores can slow down both CPU and GPU jobs.
Compare several settings on representative batches after warm-up. See
the [PyTorch tuning guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
for more options.
