# Combine features with a hybrid descriptor

Use a {ref}`hybrid descriptor <model[standard]/descriptor[hybrid]>` when a single fitting network should learn from several descriptions of each atom.
For example, use both distances and angles in the first coordination shells and retain radial information farther away.

Follow the [water training task](../selection/overview.md#run-a-model-example) from `examples/`. The {download}`hybrid input <../../../examples/training/water/hybrid.json>` defines two components in `model.descriptor.list`.

| Component in list order | Cutoff | Features per atom                           |
| ----------------------- | ------ | ------------------------------------------- |
| [SE-A](se-e2-a.md)      | 4 Å    | $16\times 4=64$ radial and angular features |
| [SE-R](se-e2-r.md)      | 6 Å    | 16 radial features                          |

Each component uses the model's type order. You can repeat a descriptor type with different cutoffs, exclusions or type embeddings.
The largest cutoff determines how far the model must search.

If one component requires a full neighborhood, every component must require one. For example, DPA4C cannot be combined with SE-A.
In a bounded hybrid, check the [neighbor capacities](../selection/neighbors.md) of every component that selects neighbors, including `sel` for [DPA-1](dpa1.md#neighbor-selection).

The output concatenates feature columns in list order {cite:p}`Zhang_JChemPhys_2022_v156_p124107`,

```math
\mathcal D^i_{\rm hybrid} = [\mathcal D^i_1,\ldots,\mathcal D^i_n].
```

For this example, the fitting network receives 80 features per atom.
The rotation basis for a tensor fitting comes only from components that supply one, here SE-A.
To combine separate energy predictions with fixed coefficients, use a [linear energy model](../interactions/linear.md).

## Model compression

[Compression](/skills/deepmd-freeze/references/compression.md) requires every component to support it with the chosen settings.

The explanation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
