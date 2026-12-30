# Fit a QM/MM range correction

Deep Potential Range Correction (DPRc) learns a local change to an existing quantum mechanics/molecular mechanics (QM/MM) potential {cite:p}`Zeng_JChemTheoryComput_2021_v17_p6993`.
Use it when the high- and low-level methods share the MM force field and the change in the QM region and its short-range environment is the quantity of interest.
Retain the baseline calculation, including long-range electrostatics, during simulation.

## Prepare paired labels

Evaluate the same structures at both levels with the same QM region, atom order, periodic cell and MM parameters.
Store the differences as the [training labels](../../data/system.md),

```math
\Delta E=E_{\rm high}-E_{\rm low},\qquad
\Delta \mathbf F_i=\mathbf F_{i,\rm high}-\mathbf F_{i,\rm low}.
```

Use eV for energy and eV/Å for forces. If training on virials, subtract them in the same order and convention.
A shared MM energy cancels. A change to the MM force field would leave a contribution that the local exclusions below cannot generally represent.

## Separate the two regions

Give a species distinct names in the two regions. In this water example, `O` and `H` belong to the QM region and `OW` and `HW` to the MM region.
The first [hybrid](../representations/hybrid.md) component keeps QM–QM neighbors.
The second keeps only QM–MM neighbors, in either direction.
Each `exclude_types` entry is an unordered pair of indices in `type_map`.

Replace the complete `model` section of an [energy training input](../outputs/energy.md) with the one below and point `training.training_data.systems` to your paired data.
Choose [capacities](../selection/neighbors.md) for the sizes and densities in your own system.
The counts here allow one QM water molecule and a surrounding MM solvent.

```json
{
  "model": {
    "type_map": [
      "O",
      "H",
      "OW",
      "HW"
    ],
    "descriptor": {
      "type": "hybrid",
      "list": [
        {
          "type": "se_e2_a",
          "rcut": 4.0,
          "sel": [
            1,
            2,
            0,
            0
          ],
          "exclude_types": [
            [
              0,
              2
            ],
            [
              0,
              3
            ],
            [
              1,
              2
            ],
            [
              1,
              3
            ],
            [
              2,
              2
            ],
            [
              2,
              3
            ],
            [
              3,
              3
            ]
          ],
          "set_davg_zero": true
        },
        {
          "type": "se_e2_a",
          "rcut": 3.0,
          "sel": [
            1,
            2,
            8,
            16
          ],
          "exclude_types": [
            [
              0,
              0
            ],
            [
              0,
              1
            ],
            [
              1,
              1
            ],
            [
              2,
              2
            ],
            [
              2,
              3
            ],
            [
              3,
              3
            ]
          ],
          "set_davg_zero": true
        }
      ]
    },
    "fitting_net": {
      "type": "ener",
      "atom_ener": [
        null,
        null,
        0.0,
        0.0
      ]
    },
    "preset_out_bias": {
      "energy": [
        0.0,
        0.0,
        0.0,
        0.0
      ]
    }
  }
}
```

The zero means ensure that an MM atom with no QM neighbors has a zero descriptor.
For each MM type $t$, `atom_ener` selects the difference $\mathcal F_t(D_i)-\mathcal F_t(0)$.
The output bias is a separate constant. This example fixes it to zero for all four types so that an isolated MM atom contributes zero correction.
The QM networks can learn a constant shift.
Neither descriptor includes a direct MM–MM pair. MM atoms can still feel a correction through their QM neighbors.

## Check the corrected potential

On held-out structures, compare $E_{\rm low}+\Delta E_{\rm model}$ with $E_{\rm high}$ and add the predicted force correction to the low-level force on each atom.
Move an MM molecule outside the correction cutoff. Its contribution and its force from the correction should vanish.
Check this limit again after any [bias change](change-bias.md).

The derivation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
