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

## Transfer the encoder to a property model

Run these commands in the same example directory after pretraining.

<!-- unimol-property -->

```bash
dp train training/unimol/property.json --finetune unimol/model.ckpt-2.pt -o unimol_property.out.json &&
dp test -m unimol_property/model.ckpt-2.pt -s datasets/qm9/bands/validation -d unimol_property/check
```

<!-- /unimol-property -->

The [property input](property.json) keeps the two encoder layers and
sets `finetune_head` to `RANDOM` to initialize a separate fitting network.
It reads clean molecules and their [three labels](../../properties/bands/README.md)
from the original NPY splits. The target type map omits `[MASK]`.
Expect a message about the change from `origin` to `centroid`. The latter
keeps both virtual tokens at the molecular center when coordinates shift.

Check for finite property errors on 80 validation molecules. The first
three reference values in `unimol_property/check.property.out.0` are
approximately −0.2417, 0.0368 and 0.2785. The two updates demonstrate the
transfer procedure. Assess accuracy with a longer run and a separate test set.
