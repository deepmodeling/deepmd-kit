# Predict molecular gaps from a fixed DPA descriptor

Run these commands in a fresh copy of `examples/` with
`deepmd-kit[dpa-adapt]` installed. The example uses eight QM9 molecules
and the HOMO–LUMO gap in eV from each `set.000/gap.npy`. No model download
is required.

## Train a source model

```bash
dp train training/adaptation/input.json -o adapt-source.out.json
```

The source model samples one molecule per step from `sys_0000` and
`sys_0001` under `datasets/qm9/gap/train`. After two steps it writes
`adapt-source-2.pt`. Its type map includes oxygen, but neither source
molecule contains oxygen. The DPA4C Nano model uses zero output biases so the
network learns a signal even when an element-wise fit could reproduce
both labels exactly. For research, provide a trained checkpoint that
covers the symbols in `type_map.raw`.

## Fit a random forest

For a multi-task source, pass `--model-branch NAME` to `dpa-adapt fit`.

```bash
dpa-adapt fit --pretrained adapt-source-2.pt --predictor rf \
    --train-data 'datasets/qm9/gap/train/sys_000[23]' --target-key gap --output adapt-gap.pth &&
dpa-adapt predict --model adapt-gap.pth --data 'datasets/qm9/gap/test/*' --output adapt-gaps.npy &&
dpa-adapt evaluate --model adapt-gap.pth --data 'datasets/qm9/gap/test/*'
```

The regressor uses the mean descriptor of each molecule. The bundle
`adapt-gap.pth` records the absolute path and SHA-256 digest of
`adapt-source-2.pt`. Keep that checkpoint unchanged at its original path
for `predict` and `evaluate`.

The prediction array has shape `(3, 1)` in sorted test directory order.
The evaluation reports MAE and RMSE in eV and dimensionless R² for those
same three molecules.

## Compare a neural property head

```bash
dpa-adapt fit --strategy frozen_head --pretrained adapt-source-2.pt \
    --train-data 'datasets/qm9/gap/train/sys_000[23]' --valid-data datasets/qm9/gap/train/sys_0004 \
    --target-key gap --batch-size 1 --max-steps 2 --output-dir adapt-head &&
dp test -m adapt-head/model.ckpt-2.pt -s datasets/qm9/gap/test &&
python training/adaptation/check.py
```

Both fits use the same two adaptation molecules. The neural model uses a
separate validation molecule. Use a fresh directory for each fit.
Check `adapt-head/result.json` for the final checkpoint. To predict or
evaluate again, open the saved run with `dpa_adapt.NeuralModel.load("adapt-head")`.

`check.py` verifies the saved prediction order by predicting one molecule
at a time. It reopens the neural model and checks its three predictions
against the evaluation rows. It recomputes the forest MAE and RMSE from the stored labels
and compares each molecule's mean atomic descriptor before and after
fitting the head. Three test molecules suffice to check the calculation.
Use a larger independent set to measure predictive accuracy.
