# Fit three molecular properties

Run the [DPA4.5 Nano input](input.json) from `examples/`. The training
molecules are in `datasets/qm9/bands/train`. Check one validation molecule.

```bash
dp train properties/bands/input.json -o bands.out.json
dp test -m bands/model.ckpt-2.pt -s datasets/qm9/bands/validation -n 1 -d bands/check
```

The nonperiodic frames store element indices in `real_atom_types.npy`.
The three columns of `band_prop.npy` hold the HOMO energy, LUMO energy
and gap. The network averages the atomic contributions to each property
because `intensive` is true.

Check the three reference and prediction pairs in `bands/check.property.out.0`.
The first validation molecule has reference values of approximately
−0.2417, 0.0368 and 0.2785 in the dataset units. The reference gap is
the LUMO energy minus the HOMO energy. The model fits the three labels
independently.
