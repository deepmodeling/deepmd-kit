# Change the output bias of a trained model

The output bias of a trained model typically originates from the statistical results of the training dataset.

There are several scenarios where one might want to adjust the output bias after the model is trained,
such as zero-shot testing (similar to the procedure before the first step in fine-tuning)
or manually setting the output bias.

## Choose a bias mode

The model energy decomposes as `E = E_model + E_bias`, where `E_model` is
whatever the model computes (a learned network, an analytical term such as
ZBL bridging, or a `linear_ener` combination of models) and `E_bias` is the
per-type output bias.

- **`set` (`set-by-statistic`)** assigns `E_bias` directly: either the
  user-given values (`-b`), or the per-type least-squares statistic of the
  **raw data labels**. It is independent of `E_model` by definition — it
  ignores a trained network, and it equally ignores an analytical
  contribution such as the ZBL term of a bridged model. The result is
  reproducible and idempotent for a given dataset, but it contains **no
  compensation for `E_model`**: after `set`, the remaining error on the
  calibration data is the configuration-dependent `E_model` itself, plus
  any residual of the raw-label least-squares fit.
- **`change` (`change-by-statistic`)** assigns `E_bias` from the residual:
  the per-type statistic of the labels **minus the complete model
  prediction** (including any analytical bridging term), added to the
  existing bias. Use this mode for a self-consistent calibration of a
  trained (or bridged) model.

For a bridged model — or any model whose `E_model` is significantly nonzero
on the calibration data — `set` leaves `E_model` uncompensated and can absorb
its composition-correlated component into `E_bias`, so the forward pass may add
that component again. Use `change` to fit the residual against the complete
model prediction.

A model with `vacuum_ref` references every atom to an isolated atom of its
type (see [the isolated-atom energy
reference](train-energy.md#isolated-atom-energy-reference)). Its prediction
includes that reference, so `change` keeps the isolated atom at the adjusted
bias; `set` assigns the bias from the raw labels alone and loses that
meaning. Use `change` for such a model.

## Update a checkpoint

Supply the original `.pt` training checkpoint. For a deployed model, freeze the adjusted checkpoint again to create a new `.pt2` or `.pte` file.

```sh
dp change-bias model.pt -s data_dir --mode change -o model_updated.pt
dp freeze -c model_updated.pt -o model_updated.pt2
```

To set the energy bias directly, provide one value per atom type in model order.

```sh
dp change-bias model.pt -b -92.523 -187.66 -o model_updated.pt
```

For a multi-task checkpoint, select the task with `--task`.

```sh
dp change-bias multi_model.pt -s data_dir --mode change -o model_updated.pt --task model_1
```
