# Predict molecular gaps from a fixed DPA descriptor

Run these commands in a fresh copy of `examples/` with
`deepmd-kit[dpa-adapt]` installed. The example uses eight QM9 molecules
and the HOMO–LUMO gap in eV from each `set.000/gap.npy`. No model download
is required.

## Train a source model

```sh
dp train training/adaptation/input.json -o adapt-source.out.json
```

The two training steps use `sys_0000` and `sys_0001` under `datasets/qm9/gap/train`
and write `adapt-source-2.pt`. The DPA4C Nano model uses zero output biases so
the network learns a signal even when an element-wise fit could reproduce
both labels exactly. For research, provide a trained
checkpoint that covers the symbols in `type_map.raw`. For a multi-task
checkpoint, select a source task with `--model-branch`.

## Fit a random forest

```sh
dpa-adapt fit --pretrained adapt-source-2.pt --predictor rf \
    --train-data 'datasets/qm9/gap/train/sys_000[23]' --target-key gap --output adapt-gap.pth
dpaad predict --model adapt-gap.pth --data 'datasets/qm9/gap/test/*' --output adapt-gaps.npy
dpaad evaluate --model adapt-gap.pth --data 'datasets/qm9/gap/test/*'
```

The regressor uses the mean descriptor of each molecule. Keep the source
checkpoint available when reloading `adapt-gap.pth`. The prediction array has
shape `(3, 1)` in sorted test directory order. The command reports MAE and
RMSE in eV and dimensionless R² for those same three molecules.

## Compare a neural property head

```sh
dpa-adapt fit --strategy frozen_head --pretrained adapt-source-2.pt \
    --train-data 'datasets/qm9/gap/train/sys_000[23]' --valid-data datasets/qm9/gap/train/sys_0004 \
    --target-key gap --batch-size 1 --max-steps 2 --output-dir adapt-head
dp test -m adapt-head/model.ckpt-2.pt -s datasets/qm9/gap/test -n 0
python training/adaptation/check.py
```

Both fits use the same two adaptation molecules. The neural model uses a
separate validation molecule. Use a new output directory when changing the
training inputs because a completed run is reused.

`check.py` verifies the prediction order, recomputes the forest errors from
the stored labels and compares the source and frozen descriptors. With
only three test molecules the scores illustrate the calculation and cannot
establish predictive accuracy.
