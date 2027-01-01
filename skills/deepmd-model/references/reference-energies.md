# Fix and verify isolated-atom energies

With only frame energy labels, DeePMD-kit estimates a constant bias
per element from the totals. At fixed composition the labels constrain
only one combination of biases. A fitted oxygen bias in a water model
can differ from the isolated oxygen energy.

To reproduce isolated atoms, compute them with the same electronic
structure method, pseudopotentials, energy convention and units as
the labels. Keep the original total energy labels in eV. Choose the
electronic and magnetic reference state for each element explicitly.

## Decide which constraints apply

| `model.preset_out_bias.energy` | `model.fitting_net.vacuum_ref` | Result for the local fit                                                                                                                           |
| ------------------------------ | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Absent                         | Either                         | The model estimates the bias from data and leaves the network output unchanged.                                                                    |
| Assigned                       | `false`                        | The supplied value fixes the bias. The learned contribution at isolation can be nonzero.                                                           |
| Assigned                       | `true`                         | The model subtracts its own isolated-atom prediction and adds the supplied bias. In the reference state, an isolated atom has the assigned energy. |

The `v20261111` DPA4.5 and DPA4C presets enable `vacuum_ref`. To fix
isolated energies, also assign `preset_out_bias.energy` and test each
atom in its reference state. Hand-written energy fittings default to
`false`. Leave `fitting_net.atom_ener` unset when using `vacuum_ref`.

The subtracted value comes from the same network with an isolated atom
of the same type, the reference electronic state and the same auxiliary
fitting parameters. A different electronic state or moment can have
a learned energy difference. Atoms far apart in one molecule still
share its total charge and multiplicity. Their energy need not approach
the sum of the separate atomic references. Check any additional energy terms
separately. When reusing an earlier checkpoint, check both
isolated atoms and representative structures. See the padding conventions
in `dp skills read deepmd-model references/descriptors.md`.

## Choose the table format

Supply one of the following as the value of `model.preset_out_bias.energy`.

- An object keyed by symbol, such as `{"O": -8.0, "H": -1.0}`. These
  numbers illustrate the format only.
- A list of numbers in `type_map` order, such as `[-8.0, -1.0]` for
  `["O", "H"]`. `null` leaves an entry unassigned.
- A path such as `"e0.json"` to a JSON object keyed by symbol. Use an
  absolute path or one relative to the directory where `dp train` runs.
  Put the element keys at the file's top level.
- A bundled table name such as `"omol25"`. A bundled name takes
  precedence over a file with the same name.

Omit `energy` to fit its bias. An empty `energy` table still requires
values for every contributing element in training and validation.
A zero is a valid value. Include rare elements even if the statistics
sample misses them. Extra symbols outside the model type map are ignored.
The model stores the resolved values.

Check the available tables and their element coverage offline. Use
a table only when its reference matches your labels.

- The `domain_cluster` table does not specify the calculation method.
  Verify its source before using these energies.
- `mptraj` uses VASP free energy `TOTEN`.
- The UMA tables `omat24`, `omol25`, `omc25` and `odac25` come from
  fairchem (MIT license). `omol25` specifies neutral ground-state
  multiplicities.
- `openmd` uses ABACUS PBE plane waves and non-spin-polarized atoms at
  finite smearing. OpenMD uses the final unconverged energy for La.

```bash
python - <<'PY'
from deepmd.dpmodel.elements.output_bias import bundled_preset_out_bias_tables

elements = {"O", "H"}
for name, table in bundled_preset_out_bias_tables().items():
    print(name, "missing", sorted(elements - table.keys()), "H", table.get("H"))
PY
```

## Assign the state of each isolated atom

With `vacuum_ref` and `descriptor.add_chg_spin_ebd` enabled, each
assigned energy uses `descriptor.default_chg_spin` unless you supply
both `charge` and `multiplicity` alongside `value`. Without a default,
supply both fields for every assigned type. The model stores these
atomic reference states separately from the frame conditions in
`charge_spin.npy`.

For a native magnetic model, `spin` in a table entry is a **magnitude**
in the units of the input moments. If omitted it defaults to the neutral
ground-state unpaired electron count in Bohr magnetons. Specify it for
non-element type names. Supply the matching moment vector in a magnetic
single-atom check. Read `dp skills read deepmd-model references/spin.md`.

## Check the constraint directly

In a fresh `water/` from `dp skills example water`, create a two-step
test with deliberately simple numbers. The water frames use the preset's
neutral singlet default. The isolated atoms use different multiplicities.
These artificial offsets can give large training errors and are unsuitable
for a physical water fit.

```bash
export DEVICE=cpu
python - <<'PY' &&
import json
from pathlib import Path

config = json.loads(Path("quickstart/dpa4.5.json").read_text())
config["model"]["preset_out_bias"] = {
    "energy": {
        "O": {"value": -8.0, "charge": 0, "multiplicity": 3},
        "H": {"value": -1.0, "charge": 0, "multiplicity": 2},
    }
}
config["model"]["fitting_net"]["vacuum_ref"] = True
config["training"].update(disp_file="reference.out", save_ckpt="reference/model.ckpt")
with open("reference.json", "x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train reference.json -o reference.out.json
```

Use one atom, no periodic cell and the reference state of that atom.
Check energy in eV and force in eV/Å with tolerances for this small
single-precision example.

```bash
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

with infer.open_session("reference/model.ckpt-2.pt") as session:
    assert session.type_map == ("O", "H")
    for atom_type, multiplicity, expected in [(0, 3, -8.0), (1, 2, -1.0)]:
        frame = AtomicFrames(
            np.zeros((1, 1, 3)), [atom_type],
            conditions={"charge_spin": np.array([[0, multiplicity]])},
        )
        result = session.predict(frame, outputs=("energy", "force"))
        energy, force = result["energy"], result["force"]
        print(atom_type, energy, force)
        np.testing.assert_allclose(energy, expected, rtol=0, atol=1e-5)
        np.testing.assert_allclose(force, 0, rtol=0, atol=1e-5)
PY
```

For an unconditioned DPA4C model omit `charge_spin` from this call.
Repeat the check after fine-tuning or bias calibration. `dp change-bias`
can replace the stored offsets. In multi-task training keep a distinct
table on each task when the reference methods differ, even with shared
network weights.
