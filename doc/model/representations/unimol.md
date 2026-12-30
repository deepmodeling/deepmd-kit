# Pretrain Uni-Mol on molecular conformations

Uni-Mol {cite:p}`Zhou_ICLR_2023_UniMol` learns from element identities
and Cartesian coordinates. It predicts masked elements, clean coordinates
and pair distances without energy or force labels. For a labeled
molecular task, the same descriptor can feed an
[invariant property model](../outputs/property.md).

Use complete, nonperiodic molecules with at least two real atoms and at
most `max_atoms` per frame. Omit the cell and keep a molecule on one rank.
Every atom attends to every other atom. Memory for the pair representation
therefore grows quadratically with molecule size. There is no finite
interaction cutoff or guarantee that separated molecules have additive
energies. Do not use this descriptor for periodic molecular dynamics or
combine it with a full-neighborhood descriptor such as DPA4 or DPA4C.

## Run the molecular example

Install [dpdata](../../data/dpdata.md) with support for the `deepmd/npy/mixed`
and `lmdb` formats. Use a fresh copy of the source `examples/` directory,
including `datasets/qm9/bands`. From `examples/`, prepare the data once
and train the two-layer model.

```bash
python training/unimol/prepare.py
dp train training/unimol/input.json -o unimol.out.json
```

The preparation script reads the bundled QM9 coordinates without their
property labels. It creates `train.lmdb` and `validation.lmdb` under
`datasets/qm9/unimol/`. Check that the data summary reports 80 frames
for each split. Reuse those directories for later runs.

The two steps should produce `unimol/model.ckpt-2.pt` and finite values for
`token_loss`, `coord_loss` and `dist_loss` in `unimol.out`. Each pass
draws fresh validation masks. Compare trends over many batches because
two successive validation values can measure different masked sites.

## Configure pretraining

Use [LMDB data](../../data/system.md) with one conformation per frame,
coordinates in Å and element names that match `model.type_map`.
The model must include the pseudo-element `[MASK]`. Leave the source atoms
unchanged. The training procedure selects and corrupts sites itself.

| Setting                                   | Required relationship                                                               |
| ----------------------------------------- | ----------------------------------------------------------------------------------- |
| `model.descriptor.type`                   | `unimol`                                                                            |
| `model.fitting_net.type`                  | `unimol_pretrain`                                                                   |
| `loss.type`                               | `unimol`                                                                            |
| `max_atoms`                               | Set the same capacity on the descriptor and the distance head. The example uses 24. |
| `model.fitting_net.attention_heads`       | Match `model.descriptor.encoder_attention_heads`. The example uses 8.               |
| `model.descriptor.virtual_token_position` | Set to `origin` for pretraining.                                                    |

The two virtual tokens mark the beginning and end of a molecule.
Pretraining centers the clean coordinates before adding noise. Their
distance targets put the virtual tokens at that clean origin. The
centroid of the noisy coordinates can move, so it would give inconsistent
targets. For ordinary molecular predictions, the default `centroid`
keeps the representation invariant to translations of the input.

The Uni-Mol v1 vocabulary has 31 entries, including four special tokens,
26 elements and `[MASK]`. The descriptor maps element symbols to this
fixed vocabulary. The pretraining data must use supported elements.
Random replacements draw only from elements in the model's `type_map`.

## Interpret the loss

With the default settings, `mask_prob` selects 15% of the atoms in
expectation. Of those selected, 90% receive `[MASK]`, 5% receive a random
element and 5% keep their original element. All selected sites contribute
targets. Masked and randomly replaced atoms also receive independent
uniform noise from $-1$ to $1$ Å in each coordinate. Set
`leave_unmasked_prob`, `random_token_prob`, `noise_type`, `noise` and
`data_seed` under `loss` to control these draws.

| Weight field                | Default | Objective                                                                                         |
| --------------------------- | ------- | ------------------------------------------------------------------------------------------------- |
| `masked_token_loss`         | 1       | Recover each selected atom's element                                                              |
| `masked_coord_loss`         | 5       | Recover its clean Cartesian coordinates                                                           |
| `masked_dist_loss`          | 10      | Recover standardized distances to all nonpadding tokens, including itself and both virtual tokens |
| `x_norm_loss`               | 0.01    | Regularize the node feature norm                                                                  |
| `delta_pair_repr_norm_loss` | 0.01    | Regularize the norm of the change in pair features                                                |

The distance channel starts from a Gaussian expansion of each pair
distance with an affine transform for the ordered pair of elements.
Projection gives an attention bias for each head. Each layer passes its
attention scores before softmax to the next layer as the pair bias.
This lets the coordinate and distance objectives use the accumulated
pair information.

## Convert a Uni-Mol v1 dataset

If you already have the original `train.lmdb` and `valid.lmdb` files in
`ligands/`, convert them separately. The source files contain Python
pickles. Use only trusted data, since loading a pickle can execute code.
Choose fresh output directories.

```bash
python -m deepmd.data.lmdb.unimol ligands/train.lmdb molecular_train
python -m deepmd.data.lmdb.unimol ligands/valid.lmdb molecular_valid
```

Set `training.training_data.systems` and `training.validation_data.systems`
to the resulting directories. Check the reported frame and skipped-record
counts. Each conformer becomes one frame. The converter skips unsupported
elements and molecules with fewer than two atoms. For molecules larger
than 256 atoms it keeps a sampled subset of 256 atoms. Set both model
capacities and the element list to cover the converted data. The small
QM9 example covers only H, C, N and O and at most 24 atoms.

Add `--add-2d-conformer` during conversion to include the additional
two-dimensional conformer generated by RDKit. This option requires RDKit
only at conversion time.

## Use released weights

The released Uni-Mol v1 encoder has 15 layers, width 512, 64 attention
heads and 128 Gaussian functions. Its weights do not fit the two-layer
example. To read a local `mol_pre_all_h_220816.pt` or
`mol_pre_no_h_220816.pt` file, use
`deepmd.execution.bindings.unimol.descriptor_from_unimol_checkpoint` with
the file path. Match the presence of hydrogens to the chosen weights.
The function returns the descriptor. It does not restore a DeePMD-kit
training run or supply a trained property head.

Use `gelu_erf` for the exact GELU activation. The default
`single_precision_basis` evaluates the Gaussian basis in single
precision. Set `single_precision_distance` to `true` to reproduce the
single-precision distance inputs of the original training recipe.
Otherwise, pair distances use the working precision.

## Attribution

The Uni-Mol implementation derives from Uni-Mol commit `90f52c4` and
Uni-Core commit `ace6fae`, both MIT licensed, copyright (c) DP Technology.
Portions of Uni-Core derive from fairseq, MIT licensed, copyright (c)
Facebook, Inc. and its affiliates.
