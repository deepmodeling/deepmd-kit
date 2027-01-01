# Add or switch to a tabulated pair potential

Choose the operation by deciding what should happen as two atoms approach.
Use `use_srtab` to replace the learned contribution at close contact, for example with a Ziegler–Biersack–Littmark (ZBL) repulsion.
Use a `pairtab` component in a [linear model](linear.md) when the pair energy should contribute throughout its range.

Both choices require a descriptor that supports mixed types and a bounded neighborhood.
DPA4 and DPA4C require full neighborhoods. For analytical short-range repulsion in those models, use [zone bridging](../representations/dpa4.md#zone-bridging).

## Table file

Supply a whitespace-delimited text file with a distance column in Å followed by pair energies in eV.
For $T$ types there are $T(T+1)/2$ energy columns, ordered by the upper triangle of the type map, row by row.
For `["O", "H"]` the columns are distance, O–O, O–H and H–H.

Use strictly increasing distances on a uniform grid.
With $n$ rows and step $h=(r_{\max}-r_{\min})/(n-1)$, every distance at zero-based index $k$ must be within $0.01h$ of $r_{\min}+kh$.
Start the grid below the smallest separation you expect. The spline has zero slope at the first knot.
Values below the first knot can be discontinuous. Compare repulsive forces near the lower end with the original potential.
Supply a smooth decay of energy and force at the cutoff.
If the table ends before the cutoff, the model pads it with zeros when every energy in the last row is zero. Otherwise it extrapolates every pair toward zero. In a mixed table this can give a nonzero tail even to a column that ends at zero.
The extrapolation uses the difference between the last two energies as its initial slope, so the tail depends on the grid spacing.
Check the resulting energy and force near the cutoff for each pair.

Let $t_i$ denote the type index of atom $i$. The model interpolates each pair energy $u_{t_i t_j}(r)$ with a cubic spline and assigns half of each directed pair contribution to its center,

```math
U_i=\frac{1}{2}\sum_{j\in n(i)}u_{t_i t_j}(r_{ij}).
```

With both directions present, the two halves count the pair once in the total.
Allow enough [neighbor slots](../selection/neighbors.md) to retain the interaction in both directions.

## Interpolation with a short-range pairwise potential

The {download}`ZBL input <../../../examples/training/zbl/input.json>` reads {download}`H2O_tab_potential.txt <../../../examples/training/zbl/H2O_tab_potential.txt>`.
Keep the table at the path named in `use_srtab` when training from the input file.
Use an `ener` fitting network. The table uses the descriptor cutoff $r_c$.
Use `use_srtab` only on a standalone model without spin, zone bridging or `long_range`.

For the finite-difference check below, use the default [double-precision interface](../selection/precision.md). If `DP_INTERFACE_PREC` is `low`, run `export DP_INTERFACE_PREC=high` before training and keep it set for the Python check. Explicit network precision settings are independent of this variable.

Run from a fresh copy of `examples/`.

```sh
dp train training/zbl/input.json -o zbl.out.json
```

Choose positive `smin_alpha` ($\alpha$) and switch distances `sw_rmin` ($r_a$) and `sw_rmax` ($r_b$), all in Å, with $0<r_a<r_b<r_c$.
The switch depends on an exponentially weighted mean neighbor distance {cite:p}`Wang_ApplPhysLett_2019_v114_p244101`,

```math
\sigma_i =
\frac{\sum_j r_{ij}\exp(-r_{ij}/\alpha)}
     {\sum_j \exp(-r_{ij}/\alpha)}.
```

Smaller $\alpha$ puts more weight on the closest neighbor.
The table fraction $w_i$ is one below $r_a$, zero above $r_b$ and follows the [quintic switch](../representations/se-e2-a.md#distances-and-the-cutoff) between those radii.
An empty environment uses the learned contribution.
Let $E_i^{\rm learned}$ be the learned atomic energy before adding the output bias $b_{t_i}$. The combined contribution is

```math
E_i=b_{t_i}+(1-w_i)E_i^{\rm learned}+w_i U_i.
```

The example transitions from the table to the learned term between 0.5 and 0.8 Å in $\sigma_i$, below the shortest separation in the water data.
Compare the force with the negative derivative of the total energy. That derivative includes the distance dependence of the switch.
After training, check an isolated O–H pair in double precision from the same directory.

```python
import numpy as np
from deepmd import infer
from deepmd.structures import AtomicFrames

r = 0.65
h = 1e-5
coords = np.zeros((3, 2, 3))
coords[:, 1, 0] = [r - h, r, r + h]
frames = AtomicFrames(coords, [0, 1], type_map=("O", "H"))
with infer.open_session("zbl/model.ckpt-2.pt") as session:
    result = session.predict(frames, outputs=("energy", "force"))
    energy, force = result["energy"], result["force"]
force_fd = (energy[0] - energy[2]) / (2 * h)
np.testing.assert_allclose(force[1, 1, 0], force_fd, rtol=1e-6, atol=1e-6)
```

The assertion compares the hydrogen force in eV/Å along the bond to a central difference with oxygen fixed.
Repeat the check below and above the transition and for each species pair you plan to simulate.

Also check a center with two neighbors. Keep one neighbor in the switching interval and move the other across the cutoff.
The exponential weight of the departing neighbor can change the mean distance and the switching weight abruptly, even when its pair energy and force decay smoothly to zero.
Compare the energy and forces on both sides of the cutoff for your chosen `smin_alpha`.

## Combination with a pairwise potential

From `examples/`, run `dp train training/pairtab/input.json -o pairtab.out.json`. The {download}`dispersion input <../../../examples/training/pairtab/input.json>` adds {download}`dftd3.txt <../../../examples/training/pairtab/dftd3.txt>` with `weights` set to `"sum"`.
The `pairtab` component uses its own `tab_file`, `rcut` and mixed `sel`.
Here the learned term ends at 4 Å. The example table extends to 10 Å
and reaches zero over a steep final interval from 9.9 to 10 Å. Check
forces near the cutoff before using a table for dynamics.

This short example checks that the two terms run together. Check whether the reference labels include the desired dispersion correction.
If they exclude D3, train on the uncorrected labels without the table and add D3 once during simulation.

The interpolation description adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
