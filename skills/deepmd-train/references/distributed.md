# Launch distributed training and choose a sharding stage

Use `torchrun` and `dp` from the same environment on every host.
One process, called a rank, reads a local batch. Ranks synchronize
gradients for one optimizer update. PyTorch needs Gloo for CPU
communication and NCCL or RCCL for distributed GPU training.

## Check two CPU ranks

Start in an empty writable directory.

```bash
dp skills example water &&
cd water &&
DEVICE=cpu torchrun --standalone --nproc-per-node=2 --no-python dp train quickstart/dpa4c.json
```

Check the startup summary for CPU execution and two distributed
processes. Expect one `lcurve.out` and a single set of checkpoints
through `model.ckpt-2.pt`. A two-step run checks launch and file
handling. Use representative data for scaling measurements.

## Select GPUs

Make the allocated GPUs visible to every local rank. Run the following
alternatives in separate run directories containing your `input.json`.
To use one GPU, choose the zero-based index among visible devices.

```bash
DEVICE=cuda:0 dp train input.json
```

For two GPUs on one node, use an unindexed device. Each rank selects
the GPU corresponding to its local rank. PyTorch uses the `cuda`
device name on ROCm as well.

```bash
DEVICE=cuda torchrun --standalone --nproc-per-node=2 --no-python dp train input.json
```

Check the visible devices and communication support in the allocated
environment if a requested device or backend is unavailable.

```bash
python - <<'PY'
import torch
import torch.distributed as dist

print("CUDA", torch.version.cuda, "HIP", torch.version.hip)
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
if dist.is_available():
    print("Gloo", dist.is_gloo_available(), "NCCL/RCCL", dist.is_nccl_available())
PY
```

Confirm the device and process count at startup. Check process placement
on each GPU before a long run. An indexed `DEVICE=cuda:0` shared by all
ranks would direct them to the same GPU. For package and device checks
use `dp skills read deepmd-install`.

## Launch on two nodes

Use one launcher per node and the same working directory, input, data
and output paths on both. Replace `node0` with a reachable address for
the first host and choose an available port. These commands use two
visible GPUs on each node.

On the first node, run

```bash
DEVICE=cuda torchrun --nnodes=2 --node-rank=0 --nproc-per-node=2 \
    --master-addr=node0 --master-port=12321 --no-python dp train input.json
```

On the second node, run

```bash
DEVICE=cuda torchrun --nnodes=2 --node-rank=1 --nproc-per-node=2 \
    --master-addr=node0 --master-port=12321 --no-python dp train input.json
```

Expect four processes in total. If startup stalls, verify that both
launchers started, their node ranks differ, and both can reach the same
address and port. For a later stall, inspect the first worker error,
including out-of-memory failures on an unusually dense batch.

## Set batch and task policies

`training.training_data.batch_size` applies per rank. With four ranks
and two frames per rank, a full step processes eight frames. Short
batches and atom budgets can change this number. Training uses the
configured learning rate without automatic worker scaling. Recheck the
rate and the number of frames seen per update when changing rank count.

For a multi-task input, `training.task_sampling` defaults to
`"synchronized"`. All ranks select the same task and can read different
batches. With `"independent"` each rank samples a task separately. One
update may combine gradients from different tasks. The learning curve
reports the main rank's training metrics. A missing task there can still
contribute on another rank. TensorBoard training scalars average the
participating ranks for each task.

To resume, keep the launcher options on each node. Replace the training
command, including any initialization, fine-tuning or task selection
options. For a run with the resolved target input in `out.json`, use
`dp train out.json --restart model.ckpt.pt -o resumed.json`. Changing the
process count restarts sampling. Changing `task_sampling` requires
`training.reset_data_progress`. For inherited network definitions and
older sharing records, see `dp skills read deepmd-train references/restart.md`.

## Choose how much state to shard

Set `training.zero_stage` in the input. Start with replicated training
when it fits, then shard the state that limits memory. Single-process
runs use stage 0.

| Stage | Distribution and cost                                                                                                                      |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 0     | Each DistributedDataParallel (DDP) rank keeps its own parameters, gradients and optimizer state.                                           |
| 1     | Each DDP rank keeps full parameters and gradients. `ZeroRedundancyOptimizer` shards optimizer state. Multi-task training is supported.     |
| 2     | Fully Sharded Data Parallel (FSDP2) shards optimizer state, gradients and parameters. Gathered parameters stay available through backward. |
| 3     | FSDP2 also releases gathered parameters after forward and gathers them again for backward, trading communication for memory.               |

For stages 1–3 keep `training.change_bias_after_training` false. Stages
2 and 3 require FSDP2, a single task and
`training.enable_ema` and `training.enable_compile` disabled. They skip
sampled validation and exclude `validating.full_validation` and
`validating.ema_full_validation`. Evaluate saved models separately with
`dp test -m model.ckpt.pt --valid-data input.json -n 0`.

Check the enabled stage in the startup log. Sharding model state cannot
bound the memory needed for a single unusually large neighborhood.
Inspect the largest frames and tune the per-rank batch as described in
`dp skills read deepmd-train references/optimization.md`.
