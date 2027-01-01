# Choose a cutoff and neighbor count

The cutoff `rcut` is a distance in Å. In a bounded neighborhood, `sel` limits how many neighbors inside that radius can contribute to each center.
A neighbor can be a periodic image, including an image of the center in a different cell.

Choose the radius for the range of the local interaction. Compare models with different radii on the same validation structures, including the environments you expect to sample in simulation.
For a bounded neighborhood, measure the counts separately at each radius.

[DPA4 and DPA4.5](../representations/dpa4.md) and [DPA4C](../representations/dpa4c.md) use every eligible neighbor inside each cutoff.
Omit `sel` for both families. Even an explicit `"sel": "auto"` leaves the neighborhood complete, skips the neighbor survey and preserves the model's normalization.
In a composite or multi-task model, only components that need neighbor counts or minimum distances request a survey.
Training can still compute statistics for density normalization, calibration and output biases.

## Measure the counts

Run both commands from the `water/` directory created by the {doc}`quickstart </examples/quickstart/README>`.
The following example sizes a bounded descriptor at the same 6 Å cutoff as the water model.

```bash
dp neighbor-stat -s datasets/water/tiny -r 6.0 -t O H
dp neighbor-stat -s datasets/water/tiny -r 6.0 -t O H --mixed-type
```

The first command reports per-type counts of `[35 67]`. Across centers and frames, the largest oxygen count is 35 and the largest hydrogen count is 67.
The second reports `[101]`, the maximum total count at any one center.
The separate maxima can occur at different centers. Adding them can overestimate the mixed count.

The survey counts neighbors at distances strictly below `rcut`.
A bounded neighbor list can also contain images exactly at `rcut`. The descriptor determines their weight.

`dp neighbor-stat` surveys the stored structures independently of the training configuration.
During training, the survey respects frame-size and minimum-distance filters. Each array frame with positive `numb_copy` contributes once.
For each LMDB source, both surveys sample at most 2,000 eligible frames without replacement. The reported maxima and minimum distance apply to the sample.

The minimum neighbor distance is about 0.915 Å in this sample.
Investigate an unexpectedly small distance before training. Check the length units, cell vectors and duplicate sites.

## Apply the count to the descriptor

| Neighborhood    | How to use the measurement                                                                                                                                                  |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Per-type slots  | For [SE-A](../representations/se-e2-a.md), [SE-R](../representations/se-e2-r.md) and [SE-T](../representations/se-e3.md), supply one capacity per type in `type_map` order. |
| Mixed slots     | For [SE-T with type embeddings](../representations/se-e3-tebd.md), use one capacity for all types together.                                                                 |
| Several cutoffs | Repeat the count for each component's cutoff and selection rule.                                                                                                            |

Use the counts before subtracting excluded pairs. In a bounded [pair potential](../interactions/pairtab.md), a closer excluded neighbor can occupy the last slot and displace a more distant eligible image.

The [hybrid example](../representations/hybrid.md) explicitly reserves 46 oxygen and 92 hydrogen slots at 6 Å. Both capacities exceed the measured maxima of 35 and 67 on the two water frames.

For [DPA-1](../representations/dpa1.md#neighbor-selection) and [DPA-2](../representations/dpa2.md#neighbor-selection), keep the training values for normalization and check whether the selected export limits the number of neighbors.

For [DPA-3](../representations/dpa3.md#set-bond-and-angle-neighborhoods), run the mixed-type count at both `e_rcut` and `a_rcut`. Compare the maxima with `e_sel` and `a_sel`, respectively. In the water example, the 4 Å bond cutoff gives 36 neighbors at most and the 3 Å angle cutoff gives 13. Both fit the specified capacities of 48 and 24.

## Estimate or reuse capacities

Where supported, `"auto"` multiplies the maximum count by 1.1. Set `"auto:factor"` to change the multiplier, for example `"auto:1.2"`. Training discards the fractional part and rounds the resulting integer up to a multiple of four. Check the resolved counts in `out.json` or the file specified with `-o`.

On restart, `"auto"` reuses saved capacities when available. Explicit capacities must match the saved total for a mixed neighborhood or each saved count in the component's type order for per-type slots.
For a fresh run or a checkpoint without saved capacities, enable neighbor statistics for automatic selection. With `--skip-neighbor-stat`, provide explicit counts in these cases.

Include configurations as dense as those expected during simulation.
When the capacity is exceeded, a closer neighbor can displace a more distant one inside the cutoff and introduce a discontinuity.
Excess capacity costs memory and computation and can change the feature normalization. Choose it before training.
