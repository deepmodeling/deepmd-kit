---
name: empirical-research
description: Reproduce a DeePMD-kit defect, choose an independent numerical reference or establish a performance result at equal work.
---

# Empirical research

State the claim, a plausible competing explanation and the smallest
observation that separates them. Start at the user's command or API.
Verify the revision, loaded package and libraries, inputs and device.

## Isolate a failure

Read the full error and reproduce it with a small case that retains the
trigger. Change one condition at a time. For example, when forces differ
on a crowded center, check the selected images against a hand-ranked row.
Move an excluded pair across the selection boundary. If only a reused
session fails, alternate two inputs and repeat the first. Compare each
call to a fresh session with the same weights.

Check units, axes and precision before comparing numbers. Set tolerances
from the physical contract or reference error. Agreement with an earlier
version can preserve a shared error. Check an energy-derived force against
the negative energy derivative estimated by centered differences. Choose
a smooth point and vary the step. If a smaller step increases the error,
check for cancellation between nearly equal total energies. For virials,
strain the cell at fixed fractional coordinates. For force training,
also perturb a weight with a nonzero loss derivative. Record the worst
sample, component and error in physical units.

After a fix, repeat the original case and a nearby control. Run affected
tests on the integrated build. Inspect collection, skips and actual output
coverage. Correct a mismatched setup and repeat the affected comparisons.

## Establish a performance result

1. Match hardware, software, weights, precision, batch, edges, communication
   and requested outputs. Build each revision with matching operators.
   Freeze each from the same weights when export affects the comparison.
1. Verify predictions and required gradients. Confirm the executed path on
   both sides with a trace or call count, as in the [DPA4 kernel tests](../../../tests/python/execution/kernels/test_dpa4_accelerated.py).
   Profile the limiting work. Look for unnecessary computation, allocation,
   transfers and synchronization. A tuning sweep in `tools/kernels/`
   measures a kernel in isolation.
1. Measure baseline variation. Remove instrumentation and interleave
   repeated runs on the same devices. Separate startup, compilation and
   warm-up. Time complete training or simulation steps, including slow
   steps such as neighbor rebuilds. Synchronize asynchronous work at
   measurement boundaries.
1. Retain raw measurements. Report conditions, repetitions, median, spread,
   tail latency, throughput and peak allocated and reserved device memory.
   Investigate regressions on each affected path. A fallback, unequal work
   or a difference within measured variation leaves the speedup unproven.
