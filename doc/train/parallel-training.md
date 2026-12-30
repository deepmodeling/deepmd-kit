# Parallel training

Launch one process per GPU with [`torchrun`](https://pytorch.org/docs/stable/elastic/run.html#usage). For example, to train on four GPUs on one node, run

```bash
torchrun --standalone --nproc-per-node=4 --no-python dp train input.json
```

For two nodes with four GPUs each, run the following commands on the corresponding hosts. Both nodes must be able to reach `node0` on the specified port and access the training data.

```bash
# First node
torchrun --master-addr=node0 --master-port=12321 --nnodes=2 --node-rank=0 --nproc-per-node=4 --no-python dp train input.json
# Second node
torchrun --master-addr=node0 --master-port=12321 --nnodes=2 --node-rank=1 --nproc-per-node=4 --no-python dp train input.json
```

Each process (rank) draws its own batch. For a fixed {ref}`batch_size <training/training_data/batch_size>` of 2 frames per rank, four ranks process 8 frames per step. In [multi-task training](multi-task-training.md), all ranks sample the same task by default. Set `training.task_sampling` to `"independent"` to sample tasks separately on each rank.

## Shard training state

Set `training.zero_stage` to reduce the memory needed on each device. A single-process run always uses stage 0.

| `zero_stage` | Strategy                            | State split across ranks                                                                        |
| ------------ | ----------------------------------- | ----------------------------------------------------------------------------------------------- |
| 0 (default)  | DistributedDataParallel (DDP)       | None                                                                                            |
| 1            | DDP with ZeRO                       | Optimizer state                                                                                 |
| 2            | Fully Sharded Data Parallel (FSDP2) | Optimizer state and gradients. Parameters stay gathered after the forward pass.                 |
| 3            | FSDP2                               | Optimizer state, gradients and parameters. Ranks gather parameters again for the backward pass. |

For example, to shard the optimizer state, include this setting in the training input.

```json
{
  "training": {
    "zero_stage": 1
  }
}
```

All nonzero stages require `training.change_bias_after_training` to be `false`. Stages 2 and 3 require FSDP2 (PyTorch 2.6 or later) and a single task. Disable `training.enable_ema`, `training.enable_compile`, `validating.full_validation` and `validating.ema_full_validation` for these stages.

With stages 0 and 1, [mixture-of-experts training](../model/dpa4.md#mixture-of-experts-moe) exchanges gradients of element weights only for the elements present in that step's batches.
