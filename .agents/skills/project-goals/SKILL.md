---
name: project-goals
description: Judge scientific correctness, compatibility, test value and readiness for a DeePMD-kit contribution or review.
---

# Project goals

Correctness comes first. Identify the user operation, supported inputs
and physical result to preserve. Choose the smallest check that would
fail if the change broke that result.

## What must survive?

- **Data and predictions.** Preserve type and frame order, units, axes,
  neighbor selection, reductions and required derivatives. Keep samples
  distinct when conditions differ. In the [NiO training set](../../../examples/datasets/nio/train/0/set.000/),
  frames 3 and 13 (zero-based) have identical coordinates and cells but
  different spins and energies. For metrics, split a dataset into unequal
  batches with missing labels and real zeros. Check valid counts and
  totals before comparing the reported errors.
- **Model records.** Evaluate the same `pt_expt` weights with the
  original code and the current installation in separate environments.
  Match the [head](../../../src/python/deepmd/execution/checkpoint.py),
  input conditions and atom order. Compare energies, forces and virials
  for each input, including vacancies in bounded neighborhoods. Keep
  model-specific record conventions with the model. Test current `.pt`
  round trips, fine-tuning with reordered elements and frozen predictions
  separately. Check portable `.dp` predictions with NumPy alone.
- **Continuation.** Weights suffice for initialization. To test restart,
  use a full checkpoint from the current training run. Check
  [shared weights](../../../src/python/deepmd/execution/bindings/state.py)
  by identity. Keep task-specific conditions separate. Verify each
  trainable weight enters the optimizer once, with its own state even
  when another weight has the same shape. Compare uninterrupted training
  with the first update after a [restart](../../../src/python/deepmd/train/progress/checkpoint.py).
  Let each run choose its task and batch. Check that prefetching leaves
  the next sample unchanged. Compare sample identities, random state,
  outputs, gradients, learning rate, updated weights, buffers, optimizer
  and any scaler or moving averages. State which missing records limit
  reproducibility in older files. See [multi-task cases](../../../tests/python/train/test_multitask.py).
- **Simulation.** Run the installed client. Check element mapping, units,
  forces after ghost contributions return to their owners, and reduced
  energies and virials. Repeat across runs and neighbor rebuilds. Verify
  buffer lifetime and stream completion when input addresses change.
  Measure step time and peak memory on affected devices.

## Which tests belong?

Keep a test when removing it would leave a credible failure undetected.
Extend a case through a public interface where possible. Merge equivalent
variants and discard checks of incidental structure. Preserve distinct
failure modes. Never weaken an assertion or skip a failure to obtain a
passing run.

## How should a change be reviewed?

Check the integrated diff against its baseline and follow supported callers.
Prioritize data loss, incorrect results and broken contracts. Examine
duplication and avoidable costs by their consequences. Lead with verified
findings in order of impact, giving the location, trigger, effect and
simplest remedy. Separate existing issues, optional improvements and
unverified claims. If no actionable defect remains, say so.
