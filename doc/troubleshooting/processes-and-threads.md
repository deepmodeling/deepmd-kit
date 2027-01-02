# Choose processes and CPU threads

Allocate CPU cores and visible devices to each job first. Count the
workers used to decode data as well as the threads used for computation.

## CPU threads per process

For example, in a fresh copy of the
[water example](../examples/quickstart/README.md), use four threads
within an operator and one thread for independent operators.

```bash
export OMP_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4
export DP_INTER_OP_PARALLELISM_THREADS=1
DEVICE=cpu dp train quickstart/dpa4c.json
```

Confirm that the log reports CPU execution and the run reaches step 2.
For production jobs, compare step times after warm-up on representative
batches. If several processes compete for the same cores, reduce the
thread count per process and check {envvar}`DP_LMDB_NUM_WORKERS` for
LMDB datasets.

## Processes per node

For [distributed training](/skills/deepmd-train/references/distributed.md), launch one
process per GPU. Compare throughput at the same global batch size. A
fixed batch size per process increases the total batch when you add
processes.

For [LAMMPS](/skills/deepmd-install/references/lammps.md#mpi-for-runs-on-several-gpus),
the simulation engine divides atoms across MPI ranks. Use the MPI launcher
from the installation that built the executable. Check the binding of
each rank to its GPU and CPU cores. Compare a step-zero evaluation with
one rank before measuring a longer run.
