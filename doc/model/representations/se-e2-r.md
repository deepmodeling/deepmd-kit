# SE-R for radial features

Use {ref}`se_e2_r <model[standard]/descriptor[se_e2_r]>` when the distribution of neighbor distances by species is sufficient.
A rotation of one neighbor around the center at fixed distance leaves this center's radial features unchanged.
To resolve the resulting angle, add a shorter-range [SE-A](se-e2-a.md) component in a [hybrid descriptor](hybrid.md).

To [train SE-R alone](../selection/overview.md#run-a-model-example), replace `model.descriptor` in a copy of the [hybrid input](hybrid.md) with the second object from its `list`. It uses a 6 Å cutoff and one embedding network per neighbor type.
Set `type_one_side` to `true`. Give each type its own [capacity](../selection/neighbors.md) in model order.

## Radial average

SE-R uses the normalized radial column of the [SE-A environment matrix](se-e2-a.md#distances-and-the-cutoff).
For center $i$, write $q_{ij}$ for this scalar in slot $j$, $t_j$ for the slot's neighbor type and $\mathcal N_{t_j}$ for its network.
With $N_c$ slots in total, the descriptor uses a fixed scale of $1/5$,

```math
\mathcal D^i = \frac{1}{5 N_c}\sum_{j=1}^{N_c}\mathcal N_{t_j}(q_{ij}).
```

The sum includes vacant slots. A vacancy has zero input before normalization.
A descriptor exclusion sets the normalized input to zero. These values differ when the mean is nonzero.
The divisor uses the configured capacity, so changing `sel` can change the result even if every real neighbor still fits.
The last entry in `neuron` gives the output width, 16 in this example.
SE-R alone supplies no rotation basis for a dipole or polarizability.

## Model compression

Each embedding has one scalar input. Check [which programs use the radial tables](/skills/deepmd-freeze/references/compression.md#choose-a-compatible-model) before timing inference.

See {cite:p}`Zhang_JChemPhys_2022_v156_p124107` for the radial formulation.
The explanation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
