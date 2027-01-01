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

In a fresh copy of the source `examples/` directory, keep
`datasets/qm9/bands` in place. Prepare the two splits once and train
the two-layer model.

Follow the [molecular pretraining example](/examples/training/unimol/README.md).

The preparation script reads the bundled QM9 coordinates without their
property labels. It creates `train.lmdb` and `validation.lmdb` under
`datasets/qm9/unimol/`. Check that the data summary reports 80 frames
for each split. Reuse those directories for later runs.

The two steps should produce `unimol/model.ckpt-2.pt` and finite values for
`token_loss`, `coord_loss` and `dist_loss` in `unimol.out`.

Assess pretraining on held-out molecules. Compare validation losses
over many batches because each pass draws new masks. The
`unimol_pretrain` head does not support `dp test` or `dp embed`.
For [testing](/skills/deepmd-predict/references/held-out-evaluation.md) or
[feature extraction](/skills/deepmd-predict/references/features.md), use a supported
supervised model, such as Uni-Mol with a property head.

## Transfer to a labeled property task

Continue in the same example directory to fit and test three molecular
properties using the original labeled QM9 data.

Run the [encoder transfer and evaluation](/examples/training/unimol/README.md#transfer-the-encoder-to-a-property-model).

Use `model.finetune_head` set to `RANDOM` to start a fresh property head.
Keep the encoder architecture and token order. The source embedding
tables include rows for every token, even when the target `type_map`
uses a subset of the elements. Omit `[MASK]` from the target type map
and use `virtual_token_position` set to `centroid` for translation-invariant
predictions. With `--use-pretrain-script`, set this field explicitly.
Omitting it retains the pretrained `origin` convention, which requires
centering each input molecule. Check the validation errors for all 80
molecules in the label units. See [fine-tuning](../../train/finetuning.md)
for source selection.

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

The default `mask_prob` of 0.15 selects 15% of atoms on average.
The number of selected sites is rounded stochastically for each frame.
For a three-atom molecule, this gives zero or one selected site.
Each selected site has a 90% chance of receiving `[MASK]`, a 5% chance
of receiving a random element and a 5% chance of keeping its original
element. All selected sites contribute targets.
Masked and randomly replaced atoms also receive independent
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

For a clean distance `r` in Å, the target is `(r - DIST_MEAN) / DIST_STD`.
All datasets use the same mean and standard deviation.

```{literalinclude} ../../../src/python/deepmd/train/loss/unimol/pretraining.py
---
language: python
start-at: DIST_MEAN =
end-at: DIST_STD =
---
```

Both coordinate and distance errors use the smooth L1 loss with transition
point `loss.beta`.

For example, place C and O at 0 and 2 Å on the x axis. Their centered
positions are −1 and 1 Å. When O is selected but keeps its element,
its targets still include oxygen and its clean position. The raw
distances to the start token, C, O and the end token are
`[1, 2, 0, 1]` Å, including the zero distance to itself.

To encode the input, the descriptor applies an affine transform for the
ordered pair of elements and expands the distance in a Gaussian basis.
Projection gives an attention bias for each head. Each layer passes its
attention scores before softmax to the next layer as the pair bias.
This lets the coordinate and distance objectives use the accumulated
pair information.

## Convert a Uni-Mol v1 dataset

Use only trusted Uni-Mol files, since loading their pickled records can
execute code. Check the elements and molecule sizes before conversion.
The converter skips the entire molecule if it has fewer than two atoms
or any element outside the default vocabulary. To check the accepted
symbols, run the following Python code.

```python
from deepmd.dpmodel.descriptor.unimol.descriptor import UNIMOL_ELEMENTS

print(UNIMOL_ELEMENTS)
```

The command-line converter keeps a random subset of 256 atoms for
larger molecules, using the same subset for every conformer of a
molecule. Raising the model capacity later cannot restore omitted atoms.

Choose fresh output directories. Conversion replaces existing datasets.
For molecules of up to 256 atoms, convert the two source files in
`ligands/` separately.

```bash
python -m deepmd.integrations.unimol.conversion ligands/train.lmdb molecular_train
python -m deepmd.integrations.unimol.conversion ligands/valid.lmdb molecular_valid
```

To retain complete molecules larger than 256 atoms, use the Python
converter in place of those commands.

```python
from deepmd.integrations.unimol.conversion import convert_unimol_lmdb

for split in ("train", "valid"):
    counts = convert_unimol_lmdb(
        f"ligands/{split}.lmdb", f"molecular_{split}", max_atoms=None
    )
    print(split, counts)
```

Check `molecules`, `frames`, `cropped` and `skipped`. Each retained
conformer produces one frame. A cropped molecule counts once even
when several frames share its atom subset. The skipped count includes
rejected molecules and individual conformers with the wrong shape.
Set `training.training_data.systems` and
`training.validation_data.systems` to the respective output directories.
Check `model.type_map` against the converted elements and set `max_atoms`
on both the descriptor and the distance head to cover the largest
molecule in either split. The QM9 example covers only H, C, N and O and
at most 24 atoms.

To trace a frame back to its molecule, read
`frame["__metadata__"]["unimol_source"]` in the unpacked MessagePack frame.
Its binary `key` identifies a molecule within the original file. If you
merge datasets, retain the input file order and output frame ranges,
since different files can use the same key.
`conformer_index` is the zero-based source index or `None` for
a generated 2D conformer. `atom_count` gives the original size.
`atom_indices` lists the retained zero-based rows in source order or is
`None` for a complete molecule.

Only `--add-2d-conformer` requires RDKit. Explicit hydrogens in SMILES
can occur in source order, as in `[H]O[H]`. The converter also accepts
heavy atoms alone or followed by all hydrogens in RDKit order. It checks
the element sequence, which cannot distinguish two sites of the same
element. If the order is uncertain, keep the original conformers.
The optional 2D conformer comes last and counts toward `--max-conformers`.

## Use released weights

The released Uni-Mol v1 encoder has 15 layers, width 512, 64 attention
heads and 128 Gaussian functions. Its weights do not fit the two-layer
example. To read a local `mol_pre_all_h_220816.pt` or
`mol_pre_no_h_220816.pt` file, use
`deepmd.checkpoint.unimol.descriptor_from_unimol_checkpoint` with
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
