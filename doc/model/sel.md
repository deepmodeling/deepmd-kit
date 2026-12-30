# Determine `sel`

For a fixed-size neighbor list, `sel` sets the number of slots available per atom. A list such as `[46, 92]` reserves slots by neighbor type in `type_map` order. A descriptor that mixes types may instead use a single count. Too few slots truncate neighborhoods and can cause discontinuities as atoms move. Unused slots increase memory and computation.

Measure the largest neighbor counts in your data with the same cutoff and type map as the model. The following command uses a cutoff of 6 Å for a water dataset.

```bash
dp neighbor-stat -s data -r 6.0 -t O H
```

For example, `max_nbor_size = [38, 72]` means the largest counts observed are 38 oxygen and 72 hydrogen neighbors. The [water example](../../examples/water/se_e2_a/input.json) uses `[46, 92]` to allow for denser configurations during a simulation.

For descriptors that retain every neighbor inside the cutoff, `sel` can have a different meaning. See [DPA-1](train-se-atten.md#neighbor-selection), [DPA-2](dpa2.md#neighbor-selection) and [DPA4](dpa4.md).
