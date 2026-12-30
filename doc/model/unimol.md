# Descriptor Uni-Mol

Uni-Mol is a molecular representation model: a transformer over all atom pairs,
in which geometry enters only through pairwise distances. It was pretrained on
about 209 million RDKit conformers with three self-supervised objectives and no
energies or forces at all.

This is a port of Uni-Mol v1, faithful enough to load the released weights and
to reproduce the published objective. It exists for two reasons: to make
Uni-Mol's data and objectives available to multi-task training alongside
DFT-labelled data, and to give molecular property work a pretrained backbone.

> [!IMPORTANT]
> Uni-Mol requires complete, nonperiodic molecules with at least two real atoms
> and at most `max_atoms` atoms per frame. Keep each molecule on a single rank.
> A model cannot combine Uni-Mol with a descriptor that requires every
> neighbor within a cutoff, such as DPA4 or DPA4C.

Uni-Mol attends to all atom pairs. An energy fitting can predict molecular
energies and forces, but the model has no finite interaction cutoff and does
not support periodic molecular dynamics.

By default, the two special tokens sit at the centroid of the real atoms.
Set `virtual_token_position` to `origin` for the original Uni-Mol pretraining
objective on centered molecules.

Use `training.enable_compile` for compiled training. Models with an energy
fitting support export to `.pte` and `.pt2`.
Use a complete molecule for inference and omit the simulation cell.

## Architecture

The backbone is a 15-layer pre-layer-norm transformer of width 512 with 64
attention heads. Distances are expanded in 128 Gaussians whose affine
parameters depend on the ordered element pair, projected to one bias per head,
and added to the attention logits. Each layer's pre-softmax logits become the
next layer's bias, so the running sum of logits is a pair representation that
the pretraining heads read. Two virtual tokens wrap each molecule.

Uni-Mol's own 31-token vocabulary is kept, because the released weights are
indexed by it: four special tokens, 26 elements, then `[MASK]`. A `type_map` is
mapped onto those ids, and an element outside the vocabulary becomes `[UNK]`.

## Pretraining objective

Fifteen percent of the atoms are selected. Of those, 90% become `[MASK]`, 5%
become a random element and 5% are left alone; all three are predicted. The
masked and randomly replaced atoms also have uniform noise of ±1 Å added to
each coordinate component. Five terms are minimized:

| Term            | Weight | What it predicts                                |
| --------------- | ------ | ----------------------------------------------- |
| element         | 1      | the true element of every selected atom         |
| coordinate      | 5      | the clean coordinates, through the pair channel |
| distance        | 10     | the clean pairwise distances                    |
| node norm       | 0.01   | keeps node norms near $\sqrt{512}$              |
| pair-delta norm | 0.01   | keeps pair-delta norms near $\sqrt{64}$         |

Configure the masking rate, the 90/5/5 split, the noise and the seed under `loss`. The trainer corrupts the inputs before evaluating the model.

A masked atom is carried as a `[MASK]` pseudo-element, so the model's
`type_map` has to declare it alongside the elements.

Each dataset gets its own corruption, and the validation set is corrupted afresh
on every pass, as upstream does. The validation loss therefore measures the model
against a different set of masked atoms each time and is not comparable
step-to-step the way a fixed validation set would be; read it as a trend.

## Training

```sh
dp train examples/unimol/pretrain/input.json
```

Use [LMDB datasets](../data/system.md#lmdb-datasets) for pretraining. Set `training_data.systems` and `validation_data.systems` to the paths created by [the data converter](#converting-the-pretraining-data).

## Using the released weights

The released checkpoints, `mol_pre_all_h_220816.pt` and
`mol_pre_no_h_220816.pt`, hold weights only and load with `weights_only=True`:

```py
from deepmd.utils.unimol_checkpoint import descriptor_from_unimol_checkpoint

descriptor = descriptor_from_unimol_checkpoint("mol_pre_all_h_220816.pt")
```

Parameter names line up one to one with the ported modules, but the arrays do
not: deepmd stores a linear weight as `(num_in, num_out)` and applies it as
`x @ w`, the transpose of `torch.nn.Linear.weight`. The converter renames and
transposes every weight, so there is no "just add a prefix" path.

## Converting the pretraining data

The released archive holds `train.lmdb` and `valid.lmdb`; the example
configuration expects both, converted separately:

```sh
python -m deepmd.utils.unimol_data ligands/train.lmdb ./unimol_train --add-2d-conformer
python -m deepmd.utils.unimol_data ligands/valid.lmdb ./unimol_valid --add-2d-conformer
```

Upstream stores each molecule as a Python pickle, so the converter unpickles
whatever the file contains; run it only on data from a source you trust. What it
writes is msgpack, which carries no such risk, and the conversion happens once.

The result is an LMDB dataset in the same layout as the other datasets
published in this format: zero-padded twelve-digit keys, one msgpack frame each,
and a `__metadata__` entry. Coordinates are stored as `float32` and types as
`int32`, which is both what that format uses and what the source holds, since
upstream generated these conformers in single precision; the reader casts to
whatever precision the model asks for. Molecules carry no cell at all.

One conformer becomes one frame, so ordinary frame sampling stands in for
upstream's per-epoch conformer draw. The two-dimensional RDKit conformer that
upstream appends while loading is added at conversion time, behind that flag,
so the training data path never needs RDKit.

## How closely this matches upstream

Every component is checked against tensors dumped from upstream running
unmodified on the same inputs. The data-side transforms agree bitwise, which
means the random stream itself is reproduced, down to which atoms are masked
and what noise each one receives. The encoder, fed upstream's own attention
bias, agrees to fp64 rounding.

What remains is upstream's own use of fp32 in three places, which sets the
floor at about 1e-7 relative on the whole objective:

- the Gaussian basis is evaluated in fp32, reproduced by default and
  switchable with `single_precision_basis`;
- the distance matrix is precomputed in fp32 by upstream's data pipeline,
  while the descriptor computes distances in the working precision, which is
  more accurate and is what gradients flow through; `single_precision_distance`
  reproduces upstream's numbers instead;
- `log_softmax` and both norm regularisers are evaluated in fp32, which is
  reproduced.

The example trains in single precision.

Training trajectories cannot be reproduced exactly in any case: upstream
pretrained a pure fp16 model with fused kernels and its own Adam variant, which
places epsilon differently from PyTorch's. The example carries upstream's
optimizer values, including `adam_eps`, so the recipe matches even though the
trajectory cannot.

Uni-Mol uses the exact error-function GELU, available here as `gelu_erf`.
deepmd's `gelu` and `gelu_tf` are the tanh approximation, which differs by up
to 4.7e-4 per element.

## Attribution

The ported code follows Uni-Mol (commit `90f52c4`) and the Uni-Core modules it
builds on (commit `ace6fae`), both MIT licensed, Copyright (c) DP Technology.
Parts of Uni-Core derive in turn from fairseq, Copyright (c) Facebook, Inc. and
its affiliates, also MIT licensed. Each ported file records its provenance.
