# Train several tasks with shared weights

Use separate tasks when inputs can have different targets, for example
energies from two density functionals. Both tasks can learn one local
representation while keeping distinct output biases. For collections
with the same physical target, use sampling groups in one task instead.
See `dp skills read deepmd-train references/optimization.md`.

## Build a two-task model

In a fresh directory, extract the water input. This example shares
both networks and uses the same two frames for both tasks. The learning
curve shows which task supplied each update.
For real tasks, replace each task's data and loss in the generated JSON.

```bash
dp skills example water &&
cd water &&
export DEVICE=cpu &&
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
model = cfg["model"]
tasks = ["water_1", "water_2"]
model["shared_dict"] = {
    "elements": model.pop("type_map"),
    "environment": model.pop("descriptor"),
    "energy": {**model.pop("fitting_net"), "dim_case_embd": 2},
}
model["model_dict"] = {
    name: {"type_map": "elements", "descriptor": "environment",
           "fitting_net": "energy"}
    for name in tasks
}
model["model_dict"]["water_1"]["model_branch_alias"] = ["Default"]
model["model_dict"]["water_2"]["model_branch_alias"] = ["Water2"]
loss = cfg.pop("loss")
cfg["loss_dict"] = {name: loss for name in tasks}
train = cfg["training"]
data = train.pop("training_data")
train["data_dict"] = {name: {"training_data": data} for name in tasks}
train["model_prob"] = {"water_1": 0.5, "water_2": 0.5}
train.update(numb_steps=4, save_freq=2, seed=10,
             disp_file="multitask.out", save_ckpt="multitask/model.ckpt")
with Path("multitask.json").open("x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train multitask.json -o multitask.out.json &&
dp show multitask/model.ckpt-4.pt model-branch --json &&
cat multitask.out
```

Expect both task names and their aliases, with checkpoints at steps 2
and 4. The curve adds task suffixes such as `rmse_f_trn_water_2`.
On a single process one task supplies each batch. Training columns for
the other task show `nan`. With `training.disp_avg` set to `true`,
each task averages available metrics in that interval. A task with no
successful update still has no training metric.

## Decide what to share

Use identical task keys in `model.model_dict`, `loss_dict` and
`training.data_dict`. Give each task `training_data`, optional
`validation_data` and its own statistics cache if used. Keep the
same ordered element map across tasks. Inspect the accepted fields
with `dp doc-train-input --multi-task --out-type json_schema`. The
multi-task schema checks each loss, explicit `linear_ener` compositions
and preset overrides. Run `dp train` to validate shared components,
references and matching task keys. Inspect the resolved settings in
`multitask.out.json` before restarting.

- `model.shared_dict` stores named components. Referring to `"elements"`
  reuses settings. Referring to `"environment"` or `"energy"` ties
  parameters. Repeating identical JSON objects creates separate networks.
- A preset beside `model_dict` supplies defaults for the shared descriptor
  and fitting network, including a descriptor referenced as
  `"environment:0"` in a hybrid's `list`. A task's own preset applies to
  its local components. Without a model-wide preset, define shared
  networks in full in `shared_dict`.
- The example shares both networks. Each task has its own energy bias.
  The two-component case embedding gives the shared fitting network
  a distinct one-hot input for each task. For a fresh model use the same
  `dim_case_embd` on every branch, at least the number of tasks to
  distinguish all of them. Use zero for no task code.
- For separate fitting networks, replace the `"energy"` reference in
  each branch with a fitting object such as `{"seed": 2}` and
  `{"seed": 3}` respectively and remove the unused shared entry.
  Each task supplies gradients to the common descriptor and its own
  fitting network.
- In a mixed run, only tasks requiring neighbor measurements trigger
  a scan. Check each term's counts in its own type order.
- DPA4.5 and DPA4C use full descriptor sharing, level 0. Descriptors
  supporting partial sharing, including DPA-3, also accept a reference
  such as `"environment:1"` for sharing only the type embedding.
- To share charge-network and kernel parameters, put the complete
  long-range definition in `model.shared_dict.charges` and set
  `"long_range": "charges"` in each task. Conditions and reciprocal grid
  limits remain local to each task. See
  `dp skills read deepmd-interactions references/long-range.md`.

## Allocate updates

With a fixed `training.numb_steps`, set `training.model_prob` to a
nonnegative weight for every task with a positive sum. Weights are
normalized. Equal probabilities still allow unequal numbers of draws.
Within each task, its own system probabilities govern batch selection.

Omit `model_prob` and set `training.model_prob_policy` to
`"epoch_length"` to give tasks the same expected number of nominal epochs.
For NumPy and HDF5, changing `numb_copy` can change the draws needed
to visit every copy without changing the nominal batch count.
Without either option, task weights count NPY or HDF5 systems and
retained LMDB frames. These units can differ substantially. For
different epoch targets, replace `numb_steps` and `model_prob` with
`"num_epoch_dict": {"water_1": 2, "water_2": 1}` inside `training`.
Each target times its task's epoch length gives its sampling weight.
The sum rounded up gives the total step budget.

## Check a head and resume all tasks

```bash
dp test -m multitask/model.ckpt-4.pt --task Water2 --train-data multitask.json --data-task water_1 -n 1
```

`Water2` selects the `water_2` weights. `--data-task water_1` selects
the first task's frames independently. Expect one tested frame with
finite errors. To check which dataset was read, use distinct system
paths and confirm the reported path. In this example `Default` selects
`water_1` when the model task is omitted. For meaningful comparisons
use the matching reference labels for each head.

To replay steps 3 and 4, use a new directory under `water/`. Keep
the original task order, source paths, data contents and shared
references.

```bash
(
    mkdir replay &&
    cp -R multitask.json datasets replay/ &&
    cd replay &&
    dp train multitask.json -o multitask.out.json --restart ../multitask/model.ckpt-2.pt
)
```

Compare `replay/multitask.out` with steps 3 and 4 of the uninterrupted
run, including which task was sampled. For multiple processes read
`dp skills read deepmd-train references/distributed.md`.
For single-head transfer or export, read `dp skills read deepmd-finetune`
or `dp skills read deepmd-freeze`.
