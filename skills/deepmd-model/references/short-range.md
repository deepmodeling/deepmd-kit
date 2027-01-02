# Handle close contacts and combine energy terms

Choose the model from the energy you intend to fit. For analytical
repulsion at short range, use zone bridging. For a tabulated pair energy,
choose whether to switch to it at short range or add it across its
range. A fixed sum of energy models differs from a hybrid descriptor,
which combines features before a single fitting network.

## Add analytical repulsion to DPA4.5 or DPA4C

In a fresh `water/` directory from `dp skills example water`, copy
`quickstart/dpa4c.json` to `bridge.json`. Add `"bridging_method": "zbl"`
inside `model`, next to `preset`. Set `training.save_ckpt` to
`"bridge/model.ckpt"` and `training.disp_file` to `"bridge.out"`.
Run `dp train bridge.json -o bridge.out.json` and check both steps.
Use real element symbols in `type_map`.

- `zbl` chooses universal Ziegler–Biersack–Littmark screening. `nlh`
  selects pair-specific screening with ZBL coefficients for pairs
  containing elements heavier than uranium. The analytical term uses
  the physical distance and vanishes smoothly at `bridging_truncation`
  times the pair's covalent bond length, default 1.1. Each block cutoff
  must strictly exceed the largest such endpoint in the model type map.
  For example, with Cs in the map the default Cs–Cs endpoint is 5.104 Å,
  so a 5 Å cutoff is too short.
- For each element pair, training tracks the shortest distance in each
  frame. Minima in the same 10⁻⁶ Å bin count once. With the default
  `bridging_support` of three, this two-frame example uses the covalent
  bond length as the edge `e` for every pair. In general, the edge is
  the minimum from the requested occupied bin in increasing distance
  order, capped at the covalent bond length. Too few bins give the
  covalent bond length.
- Let `a` be `bridging_clamp`, 0.75 by default. For distances at or
  above `e` the learned term reads the physical separation. At or below
  `a × e` it reads `(1 + a) × e / 2`, with a smooth transition between
  the two regions. Use `null` to disable the transformation.
  Descriptor `exclude_types` applies to the learned
  interaction. Model `pair_exclude_types` also excludes analytical pairs.

Adding repulsion changes the residual energy the network must learn.
Train or fine-tune with the term enabled and include relevant compressed
configurations or dimer scans. Check energy and force curves throughout
the transition. An equilibrium water loss alone cannot verify the wall.

## Switch to a table or add one

Both table recipes require a mixed-type descriptor that accepts a
bounded neighbor list. Use analytical zone bridging for DPA4, DPA4.5
and DPA4C.

A pair table is whitespace-delimited text. The first column is a strictly
increasing uniform distance grid in Å. The remaining columns are pair
energies in eV in the upper triangle of `type_map`, row by row. For
`["O", "H"]` the order is O–O, O–H, H–H. Cover the shortest expected
contact and bring both energy and force smoothly to zero at the cutoff.

The following exercise produces two training inputs in a fresh `water/`
directory. The generated table tests interpolation only. Replace it with
a physical table and use labels for the intended combined potential
before fitting real data.

```bash
export DEVICE=cpu DP_INTERFACE_PREC=high
python - <<'PY' &&
import json
from pathlib import Path

import numpy as np

r = np.linspace(0.1, 4.0, 391)
u = np.maximum(1 - r / 2, 0)**4
with open("pairs.txt", "x") as stream:
    np.savetxt(stream, np.column_stack((r, 4*u, 2*u, u)))

base = json.loads(Path("quickstart/dpa4c.json").read_text())
learned = {
    "descriptor": {
        "type": "se_atten_v2", "rcut": 4.0, "rcut_smth": 3.5, "sel": 48,
        "neuron": [8, 16], "axis_neuron": 4, "attn_layer": 0, "seed": 1,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 2},
}
models = {
    "switch": {
        "type_map": ["O", "H"], **learned, "use_srtab": "pairs.txt",
        "smin_alpha": 0.1, "sw_rmin": 0.5, "sw_rmax": 0.8,
    },
    "sum": {
        "type": "linear_ener", "weights": "sum", "type_map": ["O", "H"],
        "models": [learned, {"type": "pairtab", "tab_file": "pairs.txt",
                             "rcut": 4.0, "sel": 48}],
    },
}
for name, model in models.items():
    run = dict(base["training"], disp_file=f"{name}.out", save_ckpt=f"{name}/model.ckpt")
    with open(f"{name}.json", "x") as stream:
        json.dump(dict(base, model=model, training=run), stream, indent=2)
PY
dp train switch.json -o switch.out.json &&
dp train sum.json -o sum.out.json
```

With `use_srtab`, a smooth minimum of neighbor distances determines
the switch for each central atom. Smaller positive `smin_alpha` in Å
gives the nearest neighbor more weight. Below `sw_rmin` the table
replaces the learned term. Above `sw_rmax` only the learned term remains.
The model adds the atomic bias once after blending the two terms. An
atom with no neighbors uses the learned term. Choose
`0 < sw_rmin < sw_rmax < rcut` in Å. Use an `ener` fitting. Keep this switch separate from `linear_ener`,
`bridging_method`, `spin` and `long_range`.

With `linear_ener`, each component predicts a differentiable scalar
energy. The `pairtab` component has its own `rcut` and mixed `sel`.
The table contributes throughout its range. Use `"sum"` for unit
weights, `"mean"` for an average or a list of coefficients in component
order. A second learned model can replace the table. All components
must support mixed types, cover the parent element map and use
consistent auxiliary inputs. An exclusion on one term still allows
other terms and the outer bias to contribute. Set `atom_exclude_types`
on the outer model to remove the entire atomic energy of a type.
If the labels omit a correction, fitting a sum that includes it can
teach the learned term to cancel it.

## Check a force inside the switch

All pair distances in the water frames exceed the switch interval.
For an isolated O–H pair at 0.65 Å, compare the force on H along the
O-to-H axis with the negative derivative of energy with respect to bond
length. Estimate this derivative by a central difference, including the
variation of the switch. The tolerance assumes double precision. Keep
`DP_INTERFACE_PREC=high` for training and prediction.

```bash
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

h = 1e-5
xyz = np.zeros((3, 2, 3))
xyz[:, 1, 0] = [0.65 - h, 0.65, 0.65 + h]
frames = AtomicFrames(xyz, [0, 1], type_map=("O", "H"))
with infer.open_session("switch/model.ckpt-2.pt") as session:
    result = session.predict(frames, outputs=("energy", "force"))
    energy, force = result["energy"], result["force"]
assert np.isfinite(energy).all() and np.isfinite(force).all()
fd = (energy[0] - energy[2]) / (2 * h)
np.testing.assert_allclose(force[1, 1, 0], fd, rtol=1e-6, atol=1e-6)
PY
```

Repeat on both sides of the transition for every relevant pair and
vary the difference step. For single precision choose a larger step and
check convergence before selecting a tolerance.

## Fit a local QM/MM correction

For Deep Potential Range Correction, subtract the low-level energy and
forces from the high-level values on matching structures with the same
MM force field, atom order, cell and QM region. Store the differences as
labels. Give QM and MM species distinct names. For example, with
`["O", "H", "OW", "HW"]`, use two `se_e2_a` components in `model.descriptor.list`
with `model.descriptor.type` set to `hybrid`. O and H are QM types.
OW and HW are MM types. Exclude unordered pairs of type indices so one
descriptor keeps only QM–QM pairs and the other only QM–MM pairs.

- For QM–QM features exclude `[[0,2],[0,3],[1,2],[1,3],[2,2],[2,3],[3,3]]`.
- For QM–MM features exclude `[[0,0],[0,1],[1,1],[2,2],[2,3],[3,3]]`.

Put each list in its component's `exclude_types`, use `set_davg_zero`
true in both and choose per-type capacities for each radius. Set
`fitting_net.atom_ener` to `[null, null, 0.0, 0.0]` with an `ener`
fitting and `model.preset_out_bias.energy` to four zeros. With `set_davg_zero`,
an MM atom without QM neighbors has a zero descriptor.
`atom_ener` subtracts the network prediction at zero input for each MM
type. Zero output biases prevent adding a constant back. Check that
the MM correction and its force vanish outside the correction range.
In simulation retain the baseline including electrostatics. Compare the baseline plus correction with
held-out high-level calculations.
