# Match a model to your data

For a first interatomic potential, follow the {ref}`water quickstart <water-example>`.
If you already have weights, [inspect the checkpoint](inspect.md) for the task and type order, then [check the pretrained model](pretrained.md) on your target system.

## Choose the prediction

| What you want to predict                         | Model and data requirements                                                                                                                                                                      |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Potential energy, forces and virial              | [Fit an energy](../outputs/energy.md) and differentiate it with respect to atomic coordinates and cell deformation. Use [spin energy](../outputs/spin.md) for magnetic degrees of freedom.       |
| Energy curvature or its action on a displacement | Request a [Hessian](../outputs/hessian.md) from an energy checkpoint with differentiable forces. To train on curvature, supply full reference matrices for the full or projected loss.           |
| A dipole or polarizability                       | Use a [tensor fitting](../outputs/tensor.md) and a descriptor with a rotation basis, such as SE-A.                                                                                               |
| An invariant property                            | Supply one value per frame for each [property](../outputs/property.md) component. Sum atomic contributions for extensive properties or average them for intensive properties.                    |
| Electronic structure                             | Choose [density of states](../outputs/dos.md) for an energy grid, [populations](../outputs/population.md) for atom labels or [electron density](../outputs/density.md) for spatial query points. |
| A molecular representation from conformations    | See the [Uni-Mol workflow](../representations/unimol.md) for its input and training objectives.                                                                                                  |

## Read the model definition

The quickstart selects a [DPA4C](../representations/dpa4c.md) energy model in `quickstart/dpa4c.json`.
The {ref}`preset <model-presets>` supplies the architecture. Fields written alongside it override its settings.

```{literalinclude} ../../../examples/quickstart/dpa4c.json
---
language: json
start-at: model
end-before: learning_rate
dedent: 2
---
```

Compare the {download}`explicit DPA4C input <../../../examples/quickstart/dpa4c_explicit.json>` to see the descriptor and fitting parameters specified individually.
The {download}`DPA4.5 input <../../../examples/quickstart/dpa4.5.json>` changes the architecture while keeping the same water data and element order.

The {ref}`type map <model/type_map>` assigns integer IDs in order.
Here oxygen is type 0 and hydrogen is type 1. Use this order for per-type fields, pair exclusions and type indices supplied directly to the model.
When [preparing data](../../data/system.md), include the system's own type names so that different local orders can be mapped by name.

For atom $i$ at position $\mathbf r_i$ with type $\alpha_i$, the {ref}`descriptor <model[standard]/descriptor>` represents the local environment.
The {ref}`fitting network <model[standard]/fitting_net>` maps this representation to the requested atomic quantity.
For an additive energy model with $N$ atoms,

```math
D_i = \mathcal D\!\left(\alpha_i,\{(\mathbf r_j-\mathbf r_i,\alpha_j)\}_{j\in n(i)}\right),
\qquad E = \sum_{i=1}^{N}\mathcal F(D_i,\alpha_i).
```

The neighborhood $n(i)$ can include periodic images. The frame energy is in eV.
A different fitting task can change the reduction or even the set of points on which the model predicts.
The [training input reference](../../train/train-input.rst) lists the accepted fields and defaults.

## Choose the representation and interactions

- For a local model with separate neighbor counts by type, choose [SE-A](../representations/se-e2-a.md) for distances and angles. Use [SE-R](../representations/se-e2-r.md) for radial features or [SE-T](../representations/se-e3.md) to embed pairs of neighbors explicitly. A [hybrid](../representations/hybrid.md) can use a shorter cutoff for angular information.
- To share networks across species, consider [type embeddings](../representations/type-embeddings.md) and [DPA-1](../representations/dpa1.md).
- [DPA-2](../representations/dpa2.md) starts with a wide neighborhood and exchanges messages over shorter bonds. [DPA-3](../representations/dpa3.md) uses separate cutoffs for bonds and angles.
- [DPA4](../representations/dpa4.md) resolves angular features about each bond axis. [DPA4C](../representations/dpa4c.md) supports radial tabulation at deployment with one or more blocks.
- For additional physical interactions, choose a [long-range term](../interactions/long-range.md), a [sum of energies](../interactions/linear.md), a [short-range switch](../interactions/pairtab.md) or a [QM/MM correction](../interactions/dprc.md) according to what is already included in the labels.

Choose the [cutoff and neighbor selection](neighbors.md) and [precision](precision.md) before [training](../../train/training.md).

## Run a model example

The source tree includes training tasks beyond the packaged quickstart.
Start in a fresh copy of `examples/`. The [hybrid example](../representations/hybrid.md) combines two descriptors using the same water data as the quickstart.

```sh
dp train training/hybrid/input.json -o hybrid.out.json &&
dp test -m hybrid/model.ckpt-2.pt -s datasets/water/validation -n 1
```

Check that `hybrid.out` reaches step 2 and that the test reports finite energy and force errors on a separate frame.
Use this task to try another local descriptor. In a fresh copy of `examples/`, replace only `model.descriptor` in `training/hybrid/input.json` with the object specified on the descriptor page.
Repeat the two commands. The file names come from the training settings, so they keep the `hybrid` prefix.
A short run checks data and model compatibility. Evaluate accuracy on an independent set of representative structures.

The local energy formulation follows {cite:p}`Han_CommunComputPhys_2018_v23_p629`.
The explanation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
