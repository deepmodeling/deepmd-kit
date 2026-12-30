# Choose a cutoff and neighbor count

The cutoff `rcut` is a distance in Å. In a bounded neighborhood, `sel` limits how many neighbors inside that radius can contribute to each center.
A neighbor can be a periodic image, including an image of the center in a different cell.

Choose the radius for the range of the local interaction. Compare models with different radii on the same validation structures, including the environments you expect to sample in simulation.
Measure the counts separately at each radius.

## Measure the counts

Run both commands from the `water/` directory created by the {ref}`quickstart <water-example>`.
The DPA4C example uses a 6 Å cutoff and a full neighborhood. The same data illustrate how to size a bounded descriptor for this cutoff.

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

| Neighborhood                                                                                    | How to use the measurement                                                                                                                                                                                                                           |
| ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Per-type slots in [SE-A](train-se-e2-a.md), [SE-R](train-se-e2-r.md) and [SE-T](train-se-e3.md) | Supply one capacity per neighbor type in `type_map` order. The [hybrid example](train-hybrid.md) reserves 46 oxygen and 92 hydrogen slots in its 6 Å radial component.                                                                               |
| Mixed slots in [SE-T with type embeddings](train-se-e3-tebd.md)                                 | Use one capacity for all types together.                                                                                                                                                                                                             |
| Several cutoffs in a [hybrid](train-hybrid.md)                                                  | Repeat the count for each component's cutoff and selection rule.                                                                                                                                                                                     |
| Full neighborhoods                                                                              | All eligible neighbors inside the cutoff contribute for [DPA4](dpa4.md) and [DPA4C](dpa4c.md). Check the role of `sel` in normalization or bounded export for [DPA-1](train-se-atten.md#neighbor-selection) and [DPA-2](dpa2.md#neighbor-selection). |

DPA4 (including DPA4.5) and DPA4C use every eligible neighbor inside
each cutoff. These descriptors never request a neighbor survey, even
with `sel: "auto"` on DPA4. Omit `sel` for these models. In a composite
or multi-task model, only components requiring counts or minimum
distances request measurements. This is independent of the statistics
for density normalization, calibration and output biases.

For bounded descriptors that support `"auto"`, training can determine the capacity from the data.
Inspect `sel` in the resolved training input (`out.json` by default, or the file named with `-o`). If you skip neighbor statistics, provide explicit counts.

Include configurations as dense as those expected during simulation.
When the capacity is exceeded, a closer neighbor can displace a more distant one inside the cutoff and introduce a discontinuity.
Excess capacity costs memory and computation and can change the feature normalization. Choose it before training.
