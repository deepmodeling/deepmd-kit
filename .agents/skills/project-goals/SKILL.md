---
name: project-goals
description: Judge scientific correctness, compatibility, test value and readiness for a DeePMD-kit contribution or review.
---

# Project goals

Correctness comes first. Identify the user operation, supported inputs
and public behavior to preserve. Check the applicable outcomes.

## What must survive?

- **Data and predictions.** Preserve type and frame order, units, axes,
  neighbor selection, reductions and required derivatives. Keep samples
  distinct when conditions differ. The [NiO data](../../../examples/datasets/nio/)
  include identical coordinates with different spins. Vary batch sizes,
  include missing labels and real zeros, and compare valid counts and totals.
- **Model records.** Load a genuine earlier `pt_expt` checkpoint directly
  and test a new `.pt` round trip separately. Produce the old checkpoint
  with the original release in a separate environment. Save its training
  input and an uninterrupted next step with the same data. Verify [head selection](../../../python/deepmd/checkpoint.py),
  per-task predictions, fine-tuning by element and reloaded frozen outputs.
  Weights alone support initialization. Restart also needs the optimizer
  and step. Check portable `.dp` predictions with NumPy alone.
- **Continuation.** Check [shared parameters](../../../python/deepmd/execution/bindings/state.py)
  by identity. Verify each trainable weight enters the optimizer once,
  with its own state even when another weight has the same shape.
  Compare continuous training with the first update after a [real restart](../../../python/deepmd/train/progress/checkpoint.py).
  Let each run choose its task and batch. Compare sample identities, random
  state, outputs, gradients, learning rate, updated weights, buffers,
  optimizer and any scaler or moving averages. State which missing records
  limit reproducibility in older files.
  See [multi-task cases](../../../tests/python/train/test_multitask.py).
- **Simulation.** Run the installed client. Check element mapping, units,
  forces after ghost contributions return to their owners, and reduced
  energies and virials. Repeat across runs and neighbor rebuilds. Verify
  buffer lifetime and stream completion. Measure step time and peak memory
  on affected devices.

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
