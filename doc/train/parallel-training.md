# Train on multiple processes

Use `torchrun` from the same environment as `dp`. Each process, called a rank, reads a local batch. The ranks synchronize their gradients for one update. Run only one launcher per node.

## Check a local launch

Start in an empty directory. The [water example](training.md) can check the launcher and checkpoint files with two CPU processes.

```bash
dp skills example water &&
cd water &&
DEVICE=cpu torchrun --standalone --nproc-per-node=2 --no-python dp train quickstart/dpa4c.json
```

The summary should report two distributed processes. Check that the run writes one learning curve and one set of checkpoints through `model.ckpt-2.pt`. To resume a job, append `--restart model.ckpt.pt` to its training command. Retain the rank count and data settings to [continue the sampling sequence](training-advanced.md#continue-the-sampling-sequence).

For GPU training, expose the allocated GPUs and set {envvar}`DEVICE` to `cuda` so each process uses its local rank as the GPU index. Set `--nproc-per-node` to the number of GPUs on each node. Check each process's device and the process count in the log before starting a long run.

## Launch on two nodes

Install matching packages on both hosts and expose two GPUs on each. Use a fresh shared copy of the example, with the same paths to the input, data and outputs on both nodes. Choose a reachable address for the first node and an available port. Replace `node0` with that address and run each command from the shared example root.

On the first host, use node rank 0.

```bash
DEVICE=cuda torchrun --nnodes=2 --node-rank=0 --nproc-per-node=2 --master-addr=node0 --master-port=12321 --no-python dp train quickstart/dpa4c.json
```

On the second host, use node rank 1.

```bash
DEVICE=cuda torchrun --nnodes=2 --node-rank=1 --nproc-per-node=2 --master-addr=node0 --master-port=12321 --no-python dp train quickstart/dpa4c.json
```

A launcher waits for the other node before training starts. The summary should show four processes in total.

## Set the batch and task policy

{ref}`batch_size <training/training_data/batch_size>` applies per rank. With four ranks and two frames per rank, a full step processes eight frames. The number can vary with atom budgets or short batches. Set the [learning rate](learning-rate.md) explicitly when changing the global batch size. The schedule does not scale automatically with the worker count.

For [multiple tasks](multi-task-training.md), the default {dargs:argument}`task_sampling <multi-task/training/task_sampling>` policy, `"synchronized"`, draws a common task and allows different batches on each rank. With `"independent"`, ranks draw tasks separately from the same probabilities. One update can combine gradients from several tasks. Expected task proportions agree between modes, but the updates can differ. Changing the policy on restart requires `training.reset_data_progress`, which resets both task and data sampling.

## Shard training state

Use {ref}`training.zero_stage <training/zero_stage>` to divide training state across ranks when device memory is limited. A single process uses stage 0.

| Stage | What each rank stores                                                                                                                                          |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0     | A complete model, gradients and optimizer state with DistributedDataParallel (DDP).                                                                            |
| 1     | A complete model and gradients with a share of the optimizer state.                                                                                            |
| 2     | Sharded optimizer state and gradients. Fully Sharded Data Parallel (FSDP2) keeps the gathered parameters through the backward pass.                            |
| 3     | Sharded optimizer state, gradients and parameters. FSDP2 releases the gathered parameters after the forward pass and gathers them again for the backward pass. |

Set `training.change_bias_after_training` to `false` for all nonzero stages. Check the selected stage in the startup log.

Stages 2 and 3 use FSDP2 and require a single-task input without `model_dict`. Disable `training.enable_ema`, `training.enable_compile`, `validating.full_validation` and `validating.ema_full_validation` for these stages. They also skip sampled validation during training. Run [`dp test`](../test/test.md) on saved checkpoints to evaluate held-out frames.
