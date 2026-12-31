# Pretrain Uni-Mol on molecular coordinates

Run from a fresh copy of `examples/` with the [QM9 molecules](../../datasets/qm9/bands)
in place. The preparation script uses NumPy, LMDB and MessagePack from
the DeePMD-kit installation.

<!-- unimol -->

```bash
python training/unimol/prepare.py &&
dp train training/unimol/input.json -o unimol.out.json
```

<!-- /unimol -->

[prepare.py](prepare.py) reads the coordinates and elements from
`train/0` and `validation` without the property labels. It writes 80
nonperiodic molecules to each of `train.lmdb` and `validation.lmdb`
under `datasets/qm9/unimol`. The directory appears after both splits
are ready. If it already exists, check the data before running only the
training command in a separate copy.

The [two-layer encoder](input.json) processes 20 atoms per training
molecule and 24 per validation molecule. The descriptor and distance
head both allow up to 24 atoms. The masking objective uses the extra
`[MASK]` type and generates targets from clean coordinates and element
identities.

Check for `unimol/model.ckpt-2.pt` and finite training and validation
values of `token_loss`, `coord_loss` and `dist_loss` in `unimol.out`.
Each validation pass draws fresh masks.
