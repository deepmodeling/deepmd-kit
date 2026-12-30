# Choose a cutoff and neighbor count

The cutoff `rcut` is a distance in Å. In a bounded neighborhood, `sel` limits how many neighbors inside that radius can contribute to each center.
A neighbor can be a periodic image, including an image of the center in a different cell.

Choose the radius for the range of the local interaction. Compare models with different radii on the same validation structures, including the environments you expect to sample in simulation.
For a bounded neighborhood, measure the counts separately at each radius.

[DPA4 and DPA4.5](../representations/dpa4.md) and [DPA4C](../representations/dpa4c.md) use every eligible neighbor inside each cutoff.
Omit `sel` for both families. DPA4 accepts `sel` as metadata. Even `"auto"` does not trigger a neighbor survey or affect normalization. DPA4C has no `sel` setting.
In a composite or multi-task model, only components that need neighbor counts or minimum distances request a survey.
Training can still compute statistics for density normalization, calibration and output biases.

## Measure the counts

Run both commands from the `water/` directory created by the {ref}`quickstart <water-example>`.
The following example sizes a bounded descriptor at the same 6 Å cutoff as the water model.

```bash
dp neighbor-stat -s datasets/water/tiny -r 6.0 -t O H
dp neighbor-stat -s datasets/water/tiny -r 6.0 -t O H --mixed-type
```

The first command reports `max_nbor_size: [35 67]`. Across centers and frames, the largest oxygen count is 35 and the largest hydrogen count is 67.
The second reports `[101]`, the maximum total count at any one center.
The separate maxima can occur at different centers. Adding them can overestimate the mixed count.

The minimum distance `min_nbor_dist` is about 0.915 Å in this sample.
Investigate an unexpectedly small distance before training. Check the length units, cell vectors and duplicate sites.

## Apply the count to the descriptor

| Neighborhood    | How to use the measurement                                                                                                                                                  |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Per-type slots  | For [SE-A](../representations/se-e2-a.md), [SE-R](../representations/se-e2-r.md) and [SE-T](../representations/se-e3.md), supply one capacity per type in `type_map` order. |
| Mixed slots     | For [SE-T with type embeddings](../representations/se-e3-tebd.md), use one capacity for all types together.                                                                 |
| Several cutoffs | Repeat the count for each component's cutoff and selection rule. The [hybrid example](../representations/hybrid.md) reserves 46 oxygen and 92 hydrogen slots at 6 Å.        |

For [DPA-1](../representations/dpa1.md#neighbor-selection) and [DPA-2](../representations/dpa2.md#neighbor-selection), keep the training values for normalization and check whether the selected export limits the number of neighbors.

For bounded descriptors that support `"auto"`, training can determine the capacity from the data.
Inspect `sel` in the resolved training input (`out.json` by default, or the file named with `-o`). For a fresh run with `--skip-neighbor-stat`, provide explicit counts.
Each component uses its own element order. On restart, `"auto"` reuses the counts saved in the checkpoint. Explicit capacities must match those counts.

Include configurations as dense as those expected during simulation.
When the capacity is exceeded, a closer neighbor can displace a more distant one inside the cutoff and introduce a discontinuity.
Excess capacity costs memory and computation and can change the feature normalization. Choose it before training.
