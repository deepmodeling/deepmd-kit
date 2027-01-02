# Combine energy predictions with fixed weights

Set `model.type` to `"linear_ener"` when several energy terms contribute to one potential.
For a [hybrid descriptor](../representations/hybrid.md), the fitting network acts on concatenated features.
Here each learned component has its own fitting network. The model combines its predictions with those of the other components before evaluating the loss.

The {download}`water input <../../../examples/training/water/linear.json>` adds two [DPA-1](../representations/dpa1.md) energy models with cutoffs of 4 and 6 Å.
Run it from `examples/` and check that both energy and force errors are finite across all 80 validation frames.

```sh
dp train training/water/linear.json -o linear.out.json &&
dp test -m linear/model.ckpt-2.pt -s datasets/water/validation
```

The resulting potential needs neighbors out to 6 Å.
Train it against the energy and forces of the combined interaction. Labels for the total alone do not uniquely determine how the two terms divide the energy.

## Set the weights

List the components in `model.models`. Each included center $i$ receives the [output bias](../../train/change-bias.md) $b_{t_i}$ of its type and the weighted contributions $E_{ik}$ of the components,

```math
E_i^{\rm mix}=b_{t_i}+\sum_{k=1}^{K} w_k E_{ik}.
```

Choose {ref}`weights <model[linear_ener]/weights>` explicitly.

| Input           | Coefficients for $K$ components                                                                                |
| --------------- | -------------------------------------------------------------------------------------------------------------- |
| `"sum"`         | All $w_k=1$. Use this to add a [tabulated pair interaction](pairtab.md#combination-with-a-pairwise-potential). |
| `"mean"`        | All $w_k=1/K$.                                                                                                 |
| List of numbers | One value per component in list order. Values are used as given.                                               |

Setting `atom_exclude_types` in one component leaves the other components and the outer bias intact.
To remove that type's entire atomic energy, set `atom_exclude_types` on the outer model.
For constant weights, the derivative of the weighted sum is the weighted sum of derivatives.

## Check compatibility

- Each component must predict a differentiable scalar energy and accept mixed atom types. Use the same extensive or intensive convention throughout.
- The components share a neighborhood. If one requires every neighbor within its cutoff, all must support a full neighborhood. A [pair table](pairtab.md) requires bounded selection.
- Components inherit the outer `type_map` unless given their own. Each must cover every type in the outer map. Use its own ordering for a component's pair table.
- In an ordinary weighted sum, each learned component inherits the outer `data_stat_protect` floor for normalization unless it specifies its own value.
- Components share each `fparam`, `aparam` or `charge_spin` input they use. Its width and physical meaning must agree across those components. The model provides a default for `fparam` or `charge_spin` only when all components using that input specify the same value.
- Put a [long-range term](long-range.md) on its learned component. For a periodic long-range model, use only one long-range component and leave `atom_exclude_types` and `pair_exclude_types` empty.

For analytical short-range bridging with [DPA4](../representations/dpa4.md#zone-bridging) or [DPA4C](../representations/dpa4c.md#zone-bridging), use the model's bridging settings.
An explicit `inner_potential` component requires exactly one learned sibling, matching type maps and `"sum"` weights.
For this bridge, specify `data_stat_protect` in one place or use the same value at both levels.
