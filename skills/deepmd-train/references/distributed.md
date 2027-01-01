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
DEVICE=cpu torchrun --standalone --nproc-per-node=2 --no-python dp train quickstart/dpa4c.json -l train.log
```

Global rank 0 writes the summary and appends its diagnostics to the file
selected with `-l/--log-path`. Check `train.log` for CPU execution and two
distributed processes. Expect one `lcurve.out` and one set of checkpoints
through `model.ckpt-2.pt`. Use representative data for scaling measurements.

Keep the launcher’s standard error for diagnostics from every process.
If training stops on a bad frame, look for its rank, task, source and
original frame number. Use `-v DEBUG` for more detail. The default level
is `INFO` or `2`.

## Select GPUs

Make the allocated GPUs visible to every local rank. Run the following
alternatives in separate run directories containing your `input.json`.
To use one GPU, choose the zero-based index among visible devices.

```bash
DEVICE=cuda:0 dp train input.json
```

For two GPUs on one node, use an unindexed device. Each rank selects
the GPU corresponding to its local rank.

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
update may combine gradients from different tasks. Gradients are averaged
over the total number of ranks. A parameter used on only one of two
ranks contributes half that rank's gradient to the update.

With synchronized sampling, the training curve and TensorBoard pool
observed errors across ranks for each metric. With independent sampling,
both report training metrics from rank 0. A task missing from the curve
can still supply gradients on another rank.

To resume, keep the launcher options on each node. Replace the training
command, including any initialization, fine-tuning or task selection
options. For a run with the resolved target input in `out.json`, use
`dp train out.json --restart model.ckpt.pt -o resumed.json`. Changing
the process count restarts sampling. Changing `task_sampling` requires
`training.reset_data_progress`. See
`dp skills read deepmd-train references/restart.md`.

## Shard optimizer state

Set `training.zero_stage` to `0` (default) or `1`. Both modes keep a
complete model and gradients on every rank. Stage 0 also keeps a full
copy of the optimizer state. Stage 1 divides optimizer state across
ranks and synchronizes the updated parameters. A single process uses
stage 0.

For stage 1, keep `training.change_bias_after_training` false. Check the
startup log for the sharding message. Sharding optimizer state cannot
bound the memory needed for a single unusually large neighborhood.
Inspect the largest frames and tune the per-rank batch as described in
`dp skills read deepmd-train references/optimization.md`.
