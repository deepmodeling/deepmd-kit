# Grid electron density

`reference.json` records CPU float64 results from the PyTorch `GridDensityModel`, `GridDensityLoss` and `DeepDensity.eval` at commit `ff78ea25652927d55a888ba6c433073aba02a125`. The small, untrained SeA model tests grid neighborhoods, the density readout and its derivatives.

## Reproduce the predictions

Read `data/` in file order. The `source` record gives zero-based frame and point indices into the [QM9 validation system](../../../../examples/density/dataset/qm9/C7H15NO_val/). Both frames sample the same molecule on different grids. The real atom types are the source indices minus four, in O, C, H, N type-map order. Only grid centers have the final model type X.

Reshape `coord` to (2, 24, 3) and `box` to (2, 3, 3) with cell vectors in rows. Cartesian coordinates, cell vectors and `grid` positions are in Å. The (2, 9, 1) labels in `density.npy`, predictions, MAE and RMSE use the source density unit without conversion. The dataset does not specify the physical density unit. The loss uses squared density units.

Construct `model` and load `weights` by type index and then layer index. Descriptor networks use the neighbor type and fitting networks use the center type. Each layer computes `x @ matrix + bias` with tanh except for the linear output. The atomic model computed input `statistics` once on both frames. Repeat each type's four-component `davg` and `dstd` row across all 24 neighbor slots. Output bias and scale are zero and one. Keep these values fixed across all comparisons.

Compare the (2, 9) array from `DeepDensity.eval` after freezing with `expected.density`. Every cell length exceeds twice the cutoff, so enumerating the 27 nearest cells gives an independent neighbor check. The first point of frame 0 and the second point of frame 1 have no neighbors. Both contribute to the loss. The `dp test` detail columns are label and prediction, in that order.

- `without_box` omits periodic images. `exclude_oxygen_grid_pair` excludes only the O–X pair under periodic boundaries.
- `at_atoms` replaces the grid with the listed atom positions to exercise the positive environment protection.
- `repeated_grid` uses point `i % 9` at index `i` for 4101 points per frame. Its columns sample the default 4096-point chunk boundary and the final point. Both chunked and whole-grid predictions should match the same repetition of `expected.density`.

## Reproduce the training objective

Use both frames, unit prefactors and all nine points per frame. Compare the model output with `expected.density` after removing the trailing singleton axis. Compare the mean squared residual per frame averaged over frames with `expected.loss`. The `metrics` fields `rmse_d` and `mae_d` give its square root and the mean absolute residual. Differentiate the loss before any optimizer step. Compare the derivatives with `grad_density` and `grad_weights` in the same layouts as the labels and weights. The X neighbor embedding and the fitting networks of the real elements have zero gradients.

## Partially masked grids

Use the predictions, labels and masks in `loss_cases.partial_mask` directly with the same unit prefactors. The density, label and prediction gradient arrays omit the final singleton dimension. Both frames have four grid slots. The first has two valid points with residuals 0 and 1. The second has one valid point with residual −2.

Average the squared residuals over valid points within each frame, then average the two frame means. The loss is (0.5 + 4) / 2 = 2.25. Pooling points across frames would give 5 / 3. The corresponding RMSE is 1.5 and the MAE is (0.5 + 2) / 2 = 1.25. Each valid prediction gradient equals twice its residual divided by the frame count and its frame's valid point count. Excluded points have zero gradient despite their large residuals.
