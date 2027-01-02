# Atomic electron populations

`reference.json` records CPU float64 results from the PyTorch `PopulationModel` and `PopulationLoss` at commit `ff78ea25652927d55a888ba6c433073aba02a125`. The [training example](../../../../examples/properties/population/) supplies the data. The reference uses a small, fixed SeA model to isolate the two-channel readout and its loss.

## Reproduce the predictions

Read `data/` in file order with `shuffle_test=False` and `sort_atoms=False`. The periodic cells and Cartesian coordinates are in Å. The sample selects frames 0 and 49 and atoms 75, 267 and 76 (Ti, O, Ti) using zero-based indices. The second frame places O across the periodic boundary from Ti. Reshape `coord` to (2, 3, 3) and the dimensionless `aparam` to (2, 3, 1). The labels in `atomic_population.npy` count electrons in (α, β) order.

Construct `model` with identity normalization and zero output offsets. Load `weights` by type index and then layer index. Descriptor networks use the neighbor type and fitting networks use the center type. Each layer computes `x @ matrix + bias` with tanh except for the linear output. Append the atomic parameter after the three descriptor features.

Compare the model output and the single array returned by `DeepPopulation.eval` after freezing against `expected.population` with shape (2, 3, 2). Check both frames together and separately.

## Reproduce the losses and gradients

Pass both frames together with the labels under `atom_population`, three atoms per frame and both current and initial learning rates set to 1. Use `loss` to compare the weighted objective and diagnostics with `expected.loss` and `expected.metrics`. Differentiate this scalar with respect to the predictions and all 58 parameters. Compare with `grad_population` and `grad_weights` in the same layout as their inputs.

Spin is α minus β. Sum spin and each channel over atoms within each frame before computing total errors. The two frames have opposite signs of error in all three totals. Only the two atomic loss terms are divided by three. Changing only `loss_func` to `mae` or `rmse` gives `expected.mae_loss` or `expected.rmse_loss`, respectively.

## Zero residuals and empty masks

For each entry in `loss_cases`, supply its `population` prediction, `atom_population` label and `mask` directly. Use two atom slots and override `loss_func` in `loss` with the case value. All five RMSE terms use the zero subgradient of the Euclidean norm at the origin.

In `exact_match`, both atoms contribute. Their spins are 1.5 and −0.5, so the reported total spin is 1. In `all_masked`, the labels differ from the predictions, but neither atom contributes to any local error or frame total. In both cases the objective, all five loss terms, MAE and RMSE are zero. Differentiating the objective must produce a finite zero array with the prediction shape.
