# Choose DPA-3 bond and angle neighborhoods

Use DPA-3 to exchange information between atoms, bonds and angles.
A directed edge represents a neighbor of a central atom. Two bonds
from the same center form an angle. Restrict the angular neighborhood
to the shells where angular information matters, since the number of
bond pairs grows quadratically with the number of selected neighbors.

## Run a two-layer model

In a new directory run `dp skills example water` and `cd water`.
Measure the mixed neighbor counts at the two radii, then replace the
entire `model` object of the water input. This removes the DPA4C preset.

```bash
export DEVICE=cpu
dp neighbor-stat -s datasets/water/tiny -r 3.0 --mixed-type
dp neighbor-stat -s datasets/water/tiny -r 2.5 --mixed-type
python - <<'PY' &&
import json
from pathlib import Path

config = json.loads(Path("quickstart/dpa4c.json").read_text())
config["model"] = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 32, "e_dim": 16, "a_dim": 8, "nlayers": 2,
            "e_rcut": 3.0, "e_rcut_smth": 2.5, "e_sel": 24,
            "a_rcut": 2.5, "a_rcut_smth": 2.0, "a_sel": 12,
            "smooth_edge_update": True,
        },
        "seed": 1,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 2},
}
config["training"].update(disp_file="dpa3.out", save_ckpt="dpa3/model.ckpt")
with open("dpa3.json", "x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train dpa3.json -o dpa3.out.json &&
dp test -m dpa3/model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Expect maximum counts 13 and 9, respectively, on these frames. Verify
the two cutoffs, the two capacities and `nlayers` in `dpa3.out.json`,
both steps in `dpa3.out` and finite energy and force errors in the test.

## Size and normalize the neighborhoods

Set the following in `model.descriptor.repflow`. Both selections use
the nearest neighbors across all species. Check dense configurations
at each proposed radius, including periodic images.

- `e_rcut` and `e_sel` set the bond radius in Å and maximum bond count.
  `a_rcut` and `a_sel` bound the neighbors used to form angles. Keep
  `a_rcut <= e_rcut` and `a_sel <= e_sel`. The angle limit counts
  neighbors before forming pairs. For $m$ eligible bonds the angle
  channel uses all $m^2$ ordered pairs, including the diagonal.
- With the default polynomial switch, `e_rcut_smth` and `a_rcut_smth`
  start smoothing before their cutoffs. With `use_exp_switch` true
  they set decay scales. Check that the weights are negligible at
  the cutoffs. Keep `smooth_edge_update` true as in the example to
  avoid switching abruptly to the bond embedding at the angle cutoff.
- For widely varying counts, set `use_dynamic_sel` and
  `smooth_edge_update` true. For example, `e_sel: 1200`, `a_sel: 300`
  and `sel_reduce_factor: 10` still cap neighborhoods at 1200 and 300.
  The normalization uses 120 and 30. When switching from fixed selection,
  scale the two bounds and reduction factor together to keep the
  normalization unchanged.
- `n_dim`, `e_dim` and `a_dim` set atom, bond and angle widths. Try
  three layers of widths 128/64/32 with `fitting_net.neuron` set to
  `[240, 240, 240]`, or six layers of widths 256/128/32. Check memory
  on the largest batch and errors on the same held-out frames.
  `update_angle` enables feedback from angles. `sequential_update`
  requires `update_angle` true and `update_style` equal to `res_residual`.

For single precision, set both `descriptor.precision` and
`fitting_net.precision` to `float32`. For optimizer settings and loss
schedules, see `dp skills read deepmd-train references/optimization.md`.

To condition on electronic states, set `add_chg_spin_ebd` on the
descriptor and supply `charge_spin` separately from `fparam`. Use
`default_chg_spin` only when missing input has a known interpretation.
See `dp skills read deepmd-data references/molecules.md`.

Use `dp skills read deepmd-finetune references/dpa3.md` to adapt DPA-3 weights.
`a_compress_rate` changes internal angular feature widths. Freeze DPA-3
without `--compress`.
