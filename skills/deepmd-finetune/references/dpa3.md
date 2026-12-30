# Fine-tune DPA3 and share a descriptor across tasks

## Select a source

Start with a trusted local checkpoint. For a complete offline exercise,
follow `dp skills read deepmd-model references/dpa3.md` to train a
two-step model and work from the same `water/` directory. Inspect the
selected network before changing the target.

```bash
dp show dpa3/model.ckpt-2.pt --json
dp show dpa3/model.ckpt-2.pt type-map observed-type
dp neighbor-stat -s datasets/water/tiny -r 3.0 --mixed-type
dp neighbor-stat -s datasets/water/tiny -r 2.5 --mixed-type
```

Use the source's actual `descriptor.repflow.e_rcut` and `a_rcut` in Å
for the two counts on your target systems. The example uses 3.0 and 2.5.
Compare `max_nbor_size` with `e_sel` and `a_sel` respectively. Both are
limits across all species, including with dynamic selection. A denser
target can truncate neighbors. Changing the limits can also change
normalization. Inspect `sel_reduce_factor` and validate on dense frames.

Check `n_dim`, `e_dim`, `a_dim`, `nlayers`, switches, angle updates,
type embeddings, `concat_output_tebd` and fitting widths. Keep the
recorded settings for direct transfer. When `add_chg_spin_ebd` is active,
check the order and availability of frame charge and multiplicity.
Use element symbols from the checkpoint when possible. A compatible
DPA3 descriptor and shared fitting can extend the element list using
target statistics. Added elements lack learned source rows. Include
them in training and validate them separately.

## Adapt one task

Construct an input with the water data and loss. Replace the entire
`model` so the water preset cannot set unrelated fields. The two empty
networks request the stored settings with `--use-pretrain-script`.

```bash
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"] = {"type_map": ["O", "H"], "descriptor": {}, "fitting_net": {}}
cfg["learning_rate"].update(start_lr=1e-4, stop_lr=1e-5)
cfg["training"].update(disp_file="transfer.out", save_ckpt="transfer/model.ckpt")
with open("transfer.json", "x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train transfer.json --finetune dpa3/model.ckpt-2.pt --use-pretrain-script -o transfer.out.json
dp test -m transfer/model.ckpt-2.pt -s datasets/water/tiny -n 0
```

Verify `transfer.out.json` contains the DPA3 network and `transfer.out`
starts at step 1. For a study, replace the two-frame training system
and add validation systems as in
`dp skills read deepmd-finetune references/transfer.md`. Reserve a
separate test set until model selection is complete.

## Retain an existing task while fitting another

Use a shared descriptor and separate fitting networks when datasets have
different label conventions. Keep the original task's data in the mix to
measure and limit degradation. The following example deliberately reuses
the two water frames for both tasks. Replace the data for each
task before drawing scientific conclusions.

```bash
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("transfer.json").read_text())
tasks = {"Default": {}, "target": {"finetune_head": "Default"}}
for task in tasks.values():
    task.update(type_map="elements", descriptor="environment", fitting_net={})
cfg["model"] = {
    "shared_dict": {"elements": ["O", "H"], "environment": {}},
    "model_dict": tasks,
}
loss = cfg.pop("loss")
cfg["loss_dict"] = {key: loss for key in tasks}
training = cfg["training"]
data = training.pop("training_data")
training.update(
    data_dict={key: {"training_data": data} for key in tasks},
    model_prob={"Default": 1, "target": 2},
    disp_file="joint.out", save_ckpt="joint/model.ckpt", numb_steps=4,
)
with open("joint.json", "x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train joint.json --finetune dpa3/model.ckpt-2.pt --use-pretrain-script -o joint.out.json
dp show joint/model.ckpt-4.pt model-branch --json
dp test -m joint/model.ckpt-4.pt --task Default -s datasets/water/tiny -n 0
dp test -m joint/model.ckpt-4.pt --task target -s datasets/water/tiny -n 0
```

The keys in `model.model_dict`, `loss_dict` and `training.data_dict`
must match. All tasks use one ordered type map. The descriptor name
`environment` ties weights. The separate fitting objects remain independent.
The relative sampling weights give `target` probability 2/3 at each step.
A training metric can be `nan` when that task received no batch in the
display interval. Check the metrics of sampled tasks and validate both.

| Target selection for ordinary energy heads                | Result                                                                                          |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Same task name as the source, omit `finetune_head`        | Transfer the head and retain its bias, as for `Default` here.                                   |
| Set `finetune_head` to a source name or alias             | Transfer that head and adjust its bias to the target labels, even if the names match.           |
| Choose `"RANDOM"` or omit the field for an unmatched name | Take the first descriptor and initialize a fresh fitting. Specify the desired fitting and loss. |

A single-task checkpoint provides `Default` and can also be selected
by its recorded `model.task`. Reserve `RANDOM` for the initialization
policy. All these fine-tuning choices start a new optimizer.

## Use one head of the multi-task source

To start a single-task fit from `target`, select it explicitly. Run in a
separate directory to preserve the previous `transfer` checkpoints.

```bash
mkdir selected
cp -R transfer.json datasets selected/
cd selected
dp train transfer.json --finetune ../joint/model.ckpt-4.pt --task target --use-pretrain-script
```

Check the log for `target`. Without a head selection, even a checkpoint
with a `Default` task can give a fresh fitting during fine-tuning.
For direct export of the original joint model's selected task, use
the following commands from `selected/`. DPA3 does not support table
compression.

```bash
dp freeze -c ../joint/model.ckpt-4.pt --task target -o target.pte
dp test -m target.pte -s datasets/water/tiny -n 0
```

Compare with the `target` checkpoint test above. The archive contains
one task. For verification on the deployment system follow
`dp skills read deepmd-freeze`.
