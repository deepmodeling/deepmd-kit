# Diagnose large prediction errors

Evaluate the same checkpoint on both training configurations and a
held-out set representing the intended use. Use [`dp test`](/skills/deepmd-predict/references/held-out-evaluation.md)
to compare energy per atom, force components and available virial labels
separately. Inspect the worst frames as well as average errors.

## Errors are large on the training set

Check one configuration against the calculation that generated its
labels. Match the [data units and layout](../data/system.md), atom order
and element names. In particular, a force is the **negative** coordinate
gradient of energy. Check the virial sign and volume factor when converting
stress. Preserve enough digits to resolve small differences between
large total energies.

Check that the reference calculations converged. For electronic-structure
data, test the energy cutoff, reciprocal-space sampling and electronic
convergence threshold on representative configurations. Investigate
outliers before deciding whether to repeat a calculation.

Compare the training and validation curves. If both errors plateau,
check the loss weights, learning rate and neighborhood coverage before
changing network size. To test capacity, vary one network width at a time
and compare the same held-out frames, training budget and several seeds.
Additional steps can increase validation error even as training error falls.

## Errors grow in dense configurations

[Measure the neighbor counts](../model/selection/neighbors.md#measure-the-counts)
at each cutoff on the densest configurations you expect. Compare each
species count with its own limit, or use `--mixed-type` to check a shared
limit. In the water example, a shared limit of 80 would miss neighbors
at 6 Å. The separate maxima are 35 and 67, but one center has 101
neighbors in total. Choose [slot capacities](../model/selection/neighbors.md#apply-the-count-to-the-descriptor)
before training because they can affect normalization. DPA4 and DPA4C
retain all eligible neighbors within each cutoff.

For periodic data, the neighbor search can include several images of
the same atom. A cutoff larger than half the cell width can therefore
be valid. Check that the simulation engine also supplies those images.
Choose the cutoff by testing which interactions the model must resolve.
For slowly decaying interactions, consider a
[long-range model](../model/interactions/long-range.md).

## Training errors are small but held-out errors are large

Compare the ranges of density, temperature, composition and short
interatomic distances in the two sets. Use [model deviation](../test/model-deviation.md)
to select configurations where independently trained models disagree.
Check them against new reference calculations. Models trained on the
same incomplete data can agree and still share a large error.

If discrepancies arise only after changing numerical settings, compare
the same weights and configurations at both
[precisions](../model/selection/precision.md). Report differences by quantity
and unit before deciding which precision is adequate.
