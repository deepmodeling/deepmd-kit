# Choose SE, DPA-1, DPA-2 or a hybrid descriptor

Start in a new directory with `dp skills example water` and `cd water`.
A descriptor turns an atom's neighborhood into features. The examples
below use one energy fitting network. To combine predictions of several
networks instead, see `dp skills read deepmd-model references/short-range.md`.

## Measure neighbors

```bash
dp neighbor-stat -s datasets/water/tiny -r 6.0 -t O H
dp neighbor-stat -s datasets/water/tiny -r 6.0 --mixed-type
```

At 6 Å the separate maxima are 35 oxygen and 67 hydrogen neighbors.
The mixed maximum is 101, since the two type maxima need not occur
together. The closest separation is about 0.915 Å. Investigate near-zero
distances, duplicated sites, length units and periodic cells before
increasing capacity.

For bounded descriptors allow headroom above the measured maxima in the
densest expected structures. The nearest neighbors take the available
slots. Exceeding capacity can displace a neighbor inside the cutoff and
cause discontinuities. Excess slots also cost memory and can enter
normalization. Keep the trained capacities at inference.

Where supported, `"sel": "auto"` estimates counts from the training data
using a factor of 1.1 and returns multiples of four. Use a string
such as `"auto:1.2"` to specify a factor greater than one. Keep the
statistics pass enabled and inspect the resolved values. Repeat the
measurement at every distinct cutoff. On restart, `auto` reuses the
saved capacities. Keep explicit counts consistent with the checkpoint.

For each LMDB source the survey samples up to 2,000 eligible frames
without replacement. Denser environments may occur outside this sample.
Check representative high-density structures before choosing a capacity.

## Train a DeepPot-SE model

The SE-A descriptor `se_e2_a` uses both radial and directional inputs.
The following command writes a small two-step input, replacing the
entire preset model.

```bash
export DEVICE=cpu
python - <<'PY' &&
import json
from pathlib import Path

config = json.loads(Path("quickstart/dpa4c.json").read_text())
config["model"] = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_e2_a", "rcut": 6.0, "rcut_smth": 0.5,
        "sel": [46, 92], "neuron": [8, 16], "axis_neuron": 4,
        "type_one_side": True, "seed": 1,
    },
    "fitting_net": {"type": "ener", "neuron": [16, 16], "resnet_dt": True, "seed": 2},
}
config["training"].update(disp_file="se.out", save_ckpt="se/model.ckpt")
with open("se.json", "x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train se.json -o se.out.json &&
dp test -m se/model.ckpt-2.pt -s datasets/water/tiny
```

Check `se.out.json` for the per-type slots, `se.out` for two updates
and the test for finite energy and force errors. Smoothing starts at
`rcut_smth` in Å and reaches zero at `rcut`. `type_one_side` true uses
the neighbor type to select the embedding network. False also uses
the central type. Here the final embedding width 16 times `axis_neuron`
4 gives 64 invariant features. A larger trial could use `[25, 50, 100]`
with `axis_neuron` 16 and fitting widths `[240, 240, 240]`.
Check validation error and cost before adopting it.

## Change the representation

For each variant, copy `se.json`, replace the **whole** `model.descriptor`
and give the run a distinct `training.save_ckpt`, `training.disp_file`
and `-o` path. Retain the element order.

| Type         | What changes                                                                                                                                                                                                                                                                 |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `se_e2_r`    | Distances by species only. Use the SE-A settings above with this type, remove `axis_neuron` and keep `type_one_side` true. Provides no rotation basis for tensor fitting.                                                                                                    |
| `se_e3`      | Explicit interactions between pairs of neighboring bonds. Use `{"type":"se_e3","rcut":3.5,"rcut_smth":3.0,"sel":"auto","neuron":[2,4,8]}`. The number of pairs grows quadratically with coordination.                                                                        |
| `se_e3_tebd` | Shared three-body network with type embeddings. Use the preceding 3.5 Å example with this type, a mixed `sel` of 32 and `tebd_dim` 8.                                                                                                                                        |
| `hybrid`     | Set `list` to complete descriptor objects in feature order. For example, combine the SE-A object above with `rcut` 4.0, `rcut_smth` 3.5 and `sel` [20, 40] with a 6 Å SE-R object. The fitting receives 64 + 16 features per atom. The largest radius sets the search range. |

For a dipole or polarizability, include a component such as SE-A that
provides a rotation basis. See `dp skills read deepmd-properties`.

## DPA-1 with neighbor attention

Use `dpa1` (alias of `se_atten`) for type embeddings and attention over
neighbors of the same center. This is a complete `model.descriptor`.

```json
{
  "type": "dpa1",
  "rcut": 4.0,
  "rcut_smth": 3.5,
  "sel": 48,
  "neuron": [
    8,
    16
  ],
  "axis_neuron": 4,
  "attn": 16,
  "attn_layer": 1,
  "seed": 1
}
```

Ordinary spin-free DPA-1 energy models use every eligible neighbor in
range. The mixed capacity `sel` still enters normalization. A bounded
export can change predictions even when all neighbors fit because empty
slots can enter smooth attention.

### Reuse an earlier checkpoint

Keep the original atom order when comparing energy, forces and virial.
In bounded DPA-1, DPA-2's `repinit` and `se_e3_tebd`, vacant slots use
the first atom's type in `concat` mode and in `strip` mode without
smoothing. Changing the first atom's type can change predictions when
vacant slots contribute after normalization. Include sparse structures
and isolated atoms in their reference states in the comparison.

### Configure the type embedding

For a separated type embedding set `tebd_input_mode` to `strip`. The
`se_atten_v2` variant fixes this mode and smooth type embeddings, so
omit both settings for that variant.

For DPA-1 radial tabulation, use a full neighborhood and train with
`tebd_input_mode` set to `strip`, `attn_layer` set to 0 and
`descriptor.resnet_dt` set to `false`. Then run `dp freeze` with
`--compress`. For models with attention, check the restrictions in
`dp skills read deepmd-freeze references/compression.md`.

## DPA-2 with two radii

Use `repinit` to describe a wider neighborhood, then `repformer` for
shorter-range exchanges. In this configuration, three-body features
enter the initial representation and two layers exchange messages.

```json
{
  "type": "dpa2",
  "repinit": {
    "rcut": 4.0,
    "rcut_smth": 3.5,
    "nsel": 48,
    "neuron": [
      8,
      16
    ],
    "axis_neuron": 4,
    "use_three_body": true,
    "three_body_rcut": 3.0,
    "three_body_rcut_smth": 2.5,
    "three_body_sel": 24
  },
  "repformer": {
    "rcut": 3.0,
    "rcut_smth": 2.5,
    "nsel": 24,
    "nlayers": 2,
    "g1_dim": 32,
    "update_g1_has_attn": false,
    "update_g2_has_attn": true,
    "update_h2": false
  },
  "seed": 1
}
```

Keep `repinit.rcut` and `repinit.nsel` strictly larger than their
`repformer` counterparts, including after automatic selection. Include
the three-body neighborhood when comparing all three capacities. As
the cutoff increases, capacity must stay the same or increase.
This example is bounded. Ordinary
spin-free energy models use full neighborhoods when `use_three_body`
is false, `repinit.tebd_input_mode` is `concat` or `strip` and both
blocks set `set_davg_zero` true. Keep these zero means to prevent empty
slots from contributing. With the default `descriptor.smooth` setting,
Repformer normalizes neighbor sums using `repformer.nsel`. Disabling
smoothing uses the valid count and can cause jumps at the cutoff.
For a separate angle graph at each layer, see
`dp skills read deepmd-model references/dpa3.md`.
