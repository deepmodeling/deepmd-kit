# Pretrain Uni-Mol on nonperiodic molecules

Use Uni-Mol to learn from element identities and clean Cartesian
coordinates in Å. Pretraining generates its own targets. It needs no
energy, force or property labels. Use complete molecules with at least
two real atoms each, no periodic cell and no pre-masked sites. Keep
each molecule on one rank. Every pair participates in attention, so
memory grows quadratically with molecule size.

## Create a small LMDB and train

Run the preparation block in `dp skills read deepmd-properties` first.
The two frames have the same element order. Write their elements and
coordinates to a fresh `clean.lmdb`. Omit cells for isolated molecules.
For the record format, see `dp skills read deepmd-data references/lmdb.md`.

```bash
python - <<'PY' &&
import json
from pathlib import Path
import lmdb
import msgpack
import numpy as np

def encode(a: np.ndarray) -> dict:
    return {"type": a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}

root = Path("molecule")
types = np.loadtxt(root / "type.raw", dtype=np.int64)
xyz = np.load(root / "set.000/coord.npy")
assert (root / "nopbc").is_file() and xyz.shape == (2, 3 * len(types))
meta = {"nframes": len(xyz), "frame_nlocs": [len(types)] * len(xyz),
        "type_map": (root / "type_map.raw").read_text().split()}
Path("clean.lmdb").mkdir()
with lmdb.open("clean.lmdb") as env, env.begin(write=True) as txn:
    for i, row in enumerate(xyz):
        frame = {"atom_types": encode(types), "coords": encode(row.reshape(-1, 3))}
        txn.put(f"{i:012d}".encode(), msgpack.packb(frame, use_bin_type=True))
    txn.put(b"__metadata__", msgpack.packb(meta, use_bin_type=True))

config = json.loads(Path("base.json").read_text())
config["model"] = {
    "type_map": ["O", "H", "[MASK]"],
    "descriptor": {
        "type": "unimol", "encoder_layers": 2, "encoder_embed_dim": 64,
        "encoder_ffn_embed_dim": 128, "encoder_attention_heads": 8,
        "max_atoms": 3, "virtual_token_position": "origin", "seed": 1,
    },
    "fitting_net": {
        "type": "unimol_pretrain", "attention_heads": 8, "max_atoms": 3, "seed": 2,
    },
}
config["loss"] = {"type": "unimol", "mask_prob": 0.5}
config["training"]["training_data"]["systems"] = ["clean.lmdb"]
Path("unimol.json").write_text(json.dumps(config, indent=2))
PY
dp train unimol.json &&
cat lcurve.out
```

Check the data summary for two frames of three atoms each. Expect
`model.ckpt-2.pt` and finite values for `token_loss_trn`, `coord_loss_trn`
and `dist_loss_trn`. For an independent check, prepare a second LMDB
of held-out molecules. Set `training.validation_data` to
`{"systems": ["validation.lmdb"], "batch_size": 1}` and inspect validation
losses over many batches. Each pass draws fresh masks. Use these losses
for pretraining evaluation. The pretraining head has no `dp test` or
energy prediction workflow.

## Match the descriptor, head and masks

- Include `[MASK]` in the model type map. Use actual element symbols in
  the source. The supported elements are C, N, O, S, H, Cl, F, Br, I,
  Si, P, B, Na, K, Al, Ca, Sn, As, Hg, Fe, Zn, Cr, Se, Gd, Au and Li.
  The element head uses 31 vocabulary entries including special tokens.
- Set both `max_atoms` values to the largest molecule size you need to
  accept. Match `attention_heads` to `encoder_attention_heads`.
  Pretraining centers the clean coordinates before adding noise. Use
  `virtual_token_position: "origin"` so the two boundary tokens stay at
  that clean origin even when the noisy centroid moves.
- `loss.mask_prob` defaults to 0.15. Selection randomly rounds the
  expected number of sites, so a small molecule can have none selected.
  This example uses 0.5 for three atoms to select at least one. Keep
  the probability strictly between zero and one.

By default 90% of selected elements become `[MASK]`, 5% are replaced
with a random model element and 5% remain unchanged. All selected
atoms contribute targets. Only masked or randomly replaced atoms
receive coordinate noise, uniform from −1 to 1 Å per component by
default. Control these choices with `leave_unmasked_prob`,
`random_token_prob`, `noise_type`, `noise` and `data_seed` under `loss`.
The first two probabilities must sum to at most one.

| Weight under `loss`         | Default | Compared quantities                                                 |
| --------------------------- | ------- | ------------------------------------------------------------------- |
| `masked_token_loss`         | 1       | Original element class of each selected atom                        |
| `masked_coord_loss`         | 5       | Three clean centered coordinates per selected atom, in Å            |
| `masked_dist_loss`          | 10      | Standardized distances from selected atoms to all nonpadding tokens |
| `x_norm_loss`               | 0.01    | Node feature norm penalty                                           |
| `delta_pair_repr_norm_loss` | 0.01    | Pair feature change norm penalty                                    |

A distance row has `max_atoms + 2` slots. It includes the atom itself
and both boundary tokens. Padding never supplies a target. The objective
standardizes distances in Å using fixed Uni-Mol v1 statistics.
The logged distance loss is dimensionless.

## Convert Uni-Mol v1 data

If you have trusted Uni-Mol v1 LMDB files, convert each split once in
a fresh directory. The input contains Python pickles, which can run
code when loaded. Choose new paths because conversion replaces the
destination.

Check molecule sizes before conversion. For molecules with more than
256 atoms, this command keeps a random subset of 256. Raising the
model's `max_atoms` later cannot recover discarded atoms. To keep larger
molecules intact, call `convert_unimol_lmdb` from
`deepmd.integrations.unimol.conversion` with `max_atoms=None` in Python.

```bash
python -m deepmd.integrations.unimol.conversion ligands/train.lmdb training.lmdb
python -m deepmd.integrations.unimol.conversion ligands/valid.lmdb validation.lmdb
```

Use the output directories in `training_data.systems` and
`validation_data.systems` under `training`. Expand the example's
`type_map` and both `max_atoms` to cover the converted molecules.
Check the reported molecule, frame, cropped-molecule and skipped-record
counts. Each conformer becomes one frame. Inspect
`frame["__metadata__"]["unimol_source"]` in the unpacked MessagePack frame.
For cropped molecules, `atom_indices` records the same subset of original
rows in each conformer. Use `key` to find the molecule in the original file.
Unsupported elements and molecules with fewer than two atoms are
skipped. Use `--add-2d-conformer` only if you want an additional RDKit
conformer and have RDKit installed. Check the source atom order including
explicit hydrogens. The 2D conformer comes last and counts toward
`--max-conformers`.

## Transfer the encoder to an invariant property

After the small pretraining run, prepare the scalar labels and
`property.json` as shown in **Prepare the scalar labels and input** in
`dp skills read deepmd-properties references/properties-and-dos.md`.
Keep the pretrained checkpoint in place. Use the same encoder and
vocabulary with a fresh property fitting network and no masking.

```bash
python - <<'PY' &&
import json
from pathlib import Path

config = json.loads(Path("property.json").read_text())
model = config["model"]
del model["preset"]
model["descriptor"] = json.loads(Path("unimol.json").read_text())["model"]["descriptor"]
model["descriptor"]["virtual_token_position"] = "centroid"
model["finetune_head"] = "RANDOM"
config["training"].update(save_ckpt="gap/model.ckpt", disp_file="gap.out")
Path("gap.json").write_text(json.dumps(config, indent=2))
PY
dp train gap.json --finetune model.ckpt-2.pt -o gap.out.json &&
dp test -m gap/model.ckpt-2.pt -s molecule -d gap/check
```

The property model reads clean O and H coordinates from `molecule`.
The first reference value in `gap/check.property.out` should be 4.5.
Testing on these two training frames checks the data and model wiring.
Use held-out molecules to assess accuracy.

## Fit an invariant property from scratch

In a fresh directory, run the preparation block in
`dp skills read deepmd-properties` and **Prepare the scalar labels and
input** in `dp skills read deepmd-properties references/properties-and-dos.md`.
In `property.json`, remove `model.preset` and replace `model.descriptor` with the `unimol`
descriptor above. Omit `virtual_token_position` to use the default
`centroid` and preserve translation invariance. Keep the real elements
in `type_map` and the labeled nonperiodic NPY system. Follow **Check the
scalar prediction** in the same recipe to train and evaluate.

## Read a released Uni-Mol encoder

This function returns a 15-layer descriptor for use in Python. Its
weights do not fit the two-layer example. The file contains no trained
property head or DeePMD-kit restart state. Match the presence of
hydrogen atoms in your data to the chosen Uni-Mol v1 weights.

```python
from deepmd.checkpoint.unimol import descriptor_from_unimol_checkpoint

descriptor = descriptor_from_unimol_checkpoint("mol_pre_all_h_220816.pt")
```
