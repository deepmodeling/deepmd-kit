# Fit three molecular properties

Run the [DPA4.5 Nano input](input.json) from `examples/`. The training
molecules are in `datasets/qm9/bands/train`. Check one validation molecule.

<!-- bands -->

```bash
dp train properties/bands/input.json -o bands.out.json &&
dp test -m bands/model.ckpt-2.pt -s datasets/qm9/bands/validation -n 1 -d bands/check
```

<!-- /bands -->

The training molecules have 20 or 22 atoms. Each validation molecule
has 24. The nonperiodic frames store element indices in `real_atom_types.npy`.
Without `charge_spin.npy`, the DPA4.5 preset assumes neutral singlets.
The three columns of `band_prop.npy` hold the highest occupied molecular
orbital (HOMO) energy, the lowest unoccupied molecular orbital (LUMO)
energy and their gap. The network averages atomic contributions to each
property because `intensive` is true.

Check the three reference and prediction pairs in `bands/check.property.out.0`.
The first validation molecule has reference values of approximately
−0.2417, 0.0368 and 0.2785. Across all 240 molecules, the stored gap
agrees with LUMO minus HOMO to about 0.0001 in the dataset's units.
The model predicts the three values without enforcing this relation.

The bundled `band_prop.npy` values have no documented unit. Verify the
unit before comparing them with the gap labels in eV in the
[DPA-ADAPT example](../../training/adaptation/README.md).
