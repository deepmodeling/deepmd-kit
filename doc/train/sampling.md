# Choose batches

Set {ref}`training_data.systems <training/training_data/systems>` to a [system](../data/system.md), a parent directory or a list of paths. Directory searches find DeePMD NPY systems and LMDB directories. [Convert HDF5 systems](/skills/deepmd-data/references/conversion.md) first and point each partition at its own directory. Check the expanded list at startup before assigning per-system settings.

Choose {ref}`batch_size <training/training_data/batch_size>` for each process. Let $n$ be the stored width of a frame, including padding slots. Use a positive integer $N$ for the frame count or slot budget.

| Value            | How the batch is formed                                                                            |
| ---------------- | -------------------------------------------------------------------------------------------------- |
| Positive integer | Request this many frames per batch. A list assigns a size to each expanded system in order.        |
| `"auto:N"`       | Request $\lceil N/n \rceil$ frames. A full batch contains at least $N$ slots. `"auto"` uses 32.    |
| `"max:N"`        | Request $\max(1, \lfloor N/n \rfloor)$ frames. A single larger frame forms its own batch.          |
| `"filter:N"`     | Use `"max:N"` and exclude systems or LMDB frames larger than $N$. Check that training data remain. |
| `"mixed:N"`      | NPY only. Draw $N$ frames, choosing a system for each frame.                                       |
| `"mix:N"`        | LMDB only. Pack frames of different sizes up to $N$ slots. A larger frame forms its own batch.     |

Keep logs, statistics caches and checkpoints separate from dataset files. Training rejects output paths that refer to these files, even for systems excluded by `"filter:N"`.

For `"mixed:N"`, the same system can be drawn more than once. If $N>1$, all systems with positive probability must have the same boundary conditions. The [mixed-type storage rules](../data/system.md#mixed-type) apply independently of batching.

For `"mix:N"`, concatenated batches count the sum of the stored frame widths (`frame_nlocs`), including existing `-1` padding. Rectangular batches count the number of frames times the largest stored width in the batch. Padding contributes no labels. An atom budget alone cannot bound memory for systems with very different neighbor counts.

Set `training.numb_steps` for a fixed step budget. For a budget in epochs, use `training.numb_epoch` for a single model or [`training.num_epoch_dict`](multi-task-training.md#allocate-the-training-steps) with `model_dict`, even for one named task. Epoch counts can be fractional.

An epoch sets a nominal step budget. For each NPY system with at least one positive copy count, let $F$ be the total stored frame count across all sets and $B$ the batch size. The nominal batch count is $\max(1,\lfloor F/B\rfloor)$. It is zero when all copy counts are zero. Six frames with a batch size of two give three batches, whether stored in one set or split into two sets of three. With two frames and a batch size of one, changing `numb_copy` from `[1, 1]` to `[4, 1]` leaves the budget at two steps. Drawing all copies takes five steps. Random sampling can also revisit a frame before it visits every other frame.

## Control how often a system contributes

The data summary gives the batch count `n_bch` and system probability `prob`. A [training group](#combine-collections) is chosen once per batch. Within an NPY group, the system is chosen once per batch or, for `"mixed:N"`, once per frame.

- `auto_prob: "prob_sys_size"` allocates draws in proportion to batch counts. To assign 60% to the first two systems and 40% to the third, use `"prob_sys_size;0:2:0.6;2:3:0.4"`. Indices follow the expansion order after `filter:N`. The ending indices are exclusive. NPY systems outside the ranges receive zero weight.
- `auto_prob: "prob_uniform"` balances the expected number of sampled frames per retained system. Systems yielding 1 and 10 frames per batch receive batch probabilities of $10/11$ and $1/11$. Actual shares can change if a geometry filter rejects frames.
- {ref}`sys_probs <training/training_data/sys_probs>` sets explicit system probabilities. When selecting by batch, equal probabilities can give unequal frame counts.

In an LMDB database, `frame_system_ids` identifies the original system of each frame. Without this field the entire database is one system. The default `prob_sys_size` uses retained frame counts. Uniform sampling includes the nonempty internal systems. A pass over $M$ such systems containing $N$ retained frames draws $\lceil N/M \rceil$ frames per system before distributed padding. Smaller systems may repeat frames. Larger systems may supply a different subset each pass.

## Combine collections

Use a list of `training_data` groups to control the share of a whole collection. From a fresh copy of `examples/` in the source repository, edit `quickstart/dpa4c.json`. To draw from two water systems with different atom budgets, replace the value of `training.training_data` with this list.

```json
[
  {
    "systems": "datasets/water/train/0",
    "batch_size": "max:512",
    "prob": 0.6
  },
  {
    "systems": "datasets/water/train/2",
    "batch_size": "max:256",
    "prob": 0.4
  }
]
```

Run `dp train quickstart/dpa4c.json` from the example root. Each batch comes from one group. Check for group probabilities 0.6 and 0.4 above the two system summaries. Both rows show `prob` equal to 1 because each group has only one system.

Assigned probabilities must sum to one if every group specifies `prob`. Groups without `prob` divide the remainder in proportion to their batch counts.

A single LMDB can use block weights for its original system indices. Use nonoverlapping index ranges and positive weights for nonempty blocks. Each retained frame outside the listed blocks appears once per pass before distributed padding. Within each block, every retained frame receives the same number of complete copies. Any remaining draws sample uniformly without replacement across the block, independently of frame widths and label groups.

Omit `sys_probs` in any group containing LMDB. With multiple sources in such a group, use `prob_sys_size` or `prob_uniform`. Give an LMDB its own group to assign a separate weight or use its internal indices.

## Reuse data statistics

Initial statistics use at most `model.data_stat_nbatch` nonempty batches
per NPY system or LMDB group. NPY applies the frame copy counts in
storage order across sets. LMDB groups by stored width and indexed label
availability. Internal system IDs do not increase the group budget.
The sample includes a short last batch within the limit. Computing
statistics leaves the training cursor unchanged.

If a fitted output has no observations in that sample, its bias can
use the first later batch with valid observations. This leaves input
statistics and other outputs unchanged.

Set `training.stat_file` to an HDF5 path ending in `.h5` or `.hdf5`, or to a directory for NumPy files. The default `stat_file_mode` of `"update"` writes missing entries. Use a fresh path when the training data or model settings change. Once the cache is complete, choose `"read"` to let concurrent runs share it. Reuse requires the same effective statistics budget, source versions, sample order and copy counts. Missing or incompatible entries raise an error in read-only mode. For multiple tasks, set these fields under `training.data_dict` for each task and choose separate paths.
