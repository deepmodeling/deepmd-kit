---
name: debug-gradient-flow
description: Diagnose missing, non-finite or incorrect DeePMD-kit training gradients. Check derivatives through forces, virials and Hessians or compare eager and compiled execution.
license: LGPL-3.0-or-later
metadata:
  author: deepmd-kit
---

# Diagnose a training gradient

Identify the loss term, the parameter it should reach and a geometry with a nonzero response. Force training differentiates the energy first with respect to coordinates and then with respect to parameters. Correct energies and forces can coexist with an incorrect parameter gradient.

## Reproduce one update

1. Fix the checkpoint, selected task, training mode, precision, learning rate and consumed batch. Replay the same inputs, labels and masks. Control random layers after binding shared parameters. Check the actual parameter identity in the optimizer.
1. Follow `trainer.tasks[task_key]` through `deepmd/train/wrapper.py`. Inspect the requested outputs, loss prefactors and valid counts. Missing labels, zero targets and disabled terms have different meanings. Check metric denominators separately from the objective.
1. Isolate one term. For a scheduled energy loss, set both prefactors of the other terms to zero in a scratch input. Record any change in requested outputs or execution path. Choose a nonzero residual for one force component. Translation symmetry can make the sum of all forces vanish.
1. Clear gradients with `zero_grad(set_to_none=True)` before each backward pass. Compare predictions, scalar loss and named gradients before clipping or updating weights. For scaled training, compare unscaled values. Distinguish a missing gradient from a zero tensor or a non-finite value. A coordinate-independent bias can legitimately have no force gradient.

Use the [two-atom probe](references/gradient-probe-script.md) to compare a parameter gradient with a central difference of the same loss. Counts of nonzero gradients can hide a wrong sign, magnitude or parameter assignment.

## Locate the first disagreement

| Observation                           | Next check                                                                                                                                                     |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Inputs or outputs differ              | Compare selected neighbors, padding, exclusions, periodic images and owner mapping. Check precision and which outputs were requested.                          |
| Energy matches but derivatives differ | Check the sign of the coordinate derivative, image contributions to local forces and the strain convention for virials. Rebuild geometry at each displacement. |
| Predictions match but loss differs    | Check labels, masks, reduction, normalization, prefactors and task choice. Inspect the loss in `deepmd/dpmodel/loss/`.                                         |
| Loss matches but gradients differ     | Inspect training mode during tracing, detached tensors, higher-order differentiation and the backward of any fused operation.                                  |
| Gradients match but updates differ    | Compare optimizer membership, shared identity, clipping, scaler, learning rate and restored optimizer state.                                                   |

For a virial, strain coordinates and the cell together under the model's fixed conditions. A periodic self-image can contribute to the virial while its net force vanishes. For an energy with several contributions, check gradients by component. A detached long-range parameter can leave the energy and forces unchanged.

For a Hessian-vector product, inspect `deepmd/train/graph.py`. On a small system compare the full Hessian applied to a fixed vector with the exact projection and with the negative central difference of forces along that vector. Recompute neighbors at both displacements. Compare loss gradients for the same target and projection. See `test_projected_hessian_training` in `source/tests/production/model/test_ener_hessian_model.py`.

## Compare execution paths

Trace the selected task through `deepmd/execution/training.py`. Verify the actual implementation ran. If only compiled execution fails, compare eager, traced and compiled evaluations in training mode. An inference path can legitimately detach outputs.

Use `assert_compiled_training_matches_eager` in `source/tests/production/compile_utils.py` for energy models. Load identical state first and pass one shared batch. Match the requested outputs to the objective. The helper compares the scalar loss, named parameter gradients and physical predictions before either optimizer updates weights.

Run the relevant existing case from a scratch directory with `ROOT` set to the repository root.

```bash
python -m pytest -q -rs "$ROOT/source/tests/production/test_training.py::TestCompiledConsistency::test_compiled_dpa4_gradients_match_uncompiled"
```

Repeat the failing comparison and the original training step. For distributed training with inactive parameters, also run a second step. The next forward can expose an incomplete reduction. Report the first differing quantity, the numerical reference, the execution path and any untested devices. A short decrease in the total loss can hide an inactive term.
