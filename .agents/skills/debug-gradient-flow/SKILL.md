---
name: debug-gradient-flow
description: Diagnose missing, non-finite or incorrect DeePMD-kit training gradients, including gradients through forces and virials and differences between eager and compiled execution.
license: LGPL-3.0-or-later
metadata:
  author: deepmd-kit
---

# Diagnose a training gradient

Identify the loss term, the parameter it should reach and a geometry with a nonzero response. Force training differentiates the energy first with respect to coordinates and then with respect to parameters. Correct energies and forces can coexist with an incorrect parameter gradient.

## Reproduce one update

1. Fix the checkpoint, task, training mode, precision, learning rate and batch. Replay the same inputs, labels and validity masks. Control random layers after sharing parameters. Check the active optimizer group and the actual parameter identity.
1. Inspect the requested outputs, effective loss prefactors and valid atom or frame counts. Missing labels, zero targets and disabled terms have different meanings. Check the metric denominator separately from the objective. A flat logged metric alone cannot identify a gradient failure.
1. Isolate one term by setting both prefactors of the others to zero in a scratch input. Keep a finite nonzero residual for the selected label. For a synthetic probe, use a single force component. The sum of all forces can vanish by translation symmetry.
1. Clear gradients with `zero_grad(set_to_none=True)` before each backward pass. Compare predictions, scalar loss and named gradient tensors before clipping or updating weights. For scaled training, compare unscaled values. Distinguish a missing gradient from a zero tensor and from a non-finite value. A coordinate-independent energy bias can have no force gradient.

Use the [two-atom probe](references/gradient-probe-script.md) for a numerical check independent of the trainer. Compare the gradient projection to a central difference of the same loss. Equal counts of nonzero gradients can hide a wrong sign, magnitude or parameter assignment.

## Locate the first disagreement

| Observation                           | Next check                                                                                                                                                     |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Inputs or outputs differ              | Compare selected neighbors, padding, exclusions, periodic images and owner mapping. Check precision and which outputs were requested.                          |
| Energy matches but derivatives differ | Check the sign of the coordinate derivative, image contributions to local forces and the strain convention for virials. Rebuild geometry at each displacement. |
| Predictions match but loss differs    | Check labels, masks, reduction, normalization, prefactors and task choice. Inspect the selected loss under `deepmd/dpmodel/`.                                  |
| Loss matches but gradients differ     | Inspect training mode during tracing, detached tensors, higher-order differentiation and the backward of any fused operation.                                  |
| Gradients match but updates differ    | Compare optimizer membership, shared identity, clipping, scaler, learning rate and restored optimizer state.                                                   |

## Compare execution paths

Start with `source/tests/pt_expt/test_training.py` and its `TestCompiledConsistency` cases. The helper `assert_compiled_training_matches_eager` in `source/tests/pt_expt/compile_utils.py` copies neither weights nor data. Load identical state first and pass it one shared batch. Its comparisons cover named gradients and physical predictions. Adapt the requested outputs to the isolated objective.

Trace the task through `deepmd/pt_expt/train/training.py` and `deepmd/pt_expt/execution/training.py`. Verify the intended graph ran. If only compiled execution fails, compare eager, traced and compiled evaluations of the same training operation. Inference can legitimately detach outputs. Use the training path to check backpropagation.

Run the relevant existing case from a scratch directory with `ROOT` set to the repository root.

```bash
python -m pytest -q -rs "$ROOT/source/tests/pt_expt/test_training.py::TestCompiledConsistency::test_compiled_dpa4_gradients_match_uncompiled"
```

For a fix, repeat the failing comparison and the original training step. Report the first differing quantity, the numerical reference, the execution path and any untested devices. A short decrease in the total loss can hide an inactive term.
