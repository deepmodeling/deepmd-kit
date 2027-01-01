---
name: empirical-research
description: Design and assess evidence for DeePMD-kit correctness, compatibility, delivery and performance claims during development and review.
---

# Empirical research

Choose checks for the behavior that can change and the claims at stake.

## Choose a result that could prove the claim wrong

Identify a plausible wrong implementation and the smallest input that
would distinguish it. For a defect, reproduce it through the affected
entry point, vary one cause at a time and repeat the case and a nearby
control after the fix. Run related tests. Verify the tasks, kernels and
devices exercised and check which cases were skipped.

Record the revision, loaded package and libraries, command, model,
effective settings, inputs, seeds and precision needed to reproduce the
result. Separate observations from explanations and name any untested
conditions. Keep a regression test when removing it would leave a
credible failure undetected. Combine tests that detect the same failure.

## Use an independent reference

Check identities, order, masks and counts exactly. For numerical results,
check finiteness and set tolerances from precision, approximation error
and reference uncertainty. Report the worst discrepancy with units and
its frame, site and component. Agreement between clients that share a
kernel establishes consistency. Accuracy needs independent evidence.

Check forces against negative centered differences of energy at several
step sizes in a smooth region. Test cutoff crossings and distance ties
separately against the selection rules. For virials, deform the cell at
fixed fractional coordinates and fixed Cartesian magnetic moments. For
force training, choose a weight and input with a nonzero force loss
slope. Compare centered differences of that loss with the parameter
gradient. Include an unrelated parameter as a control and check an
optimizer update. Matching forces alone can hide a missing mixed
derivative.

To check an evaluation metric, change one comparable label while holding
the model, inputs, masks and weights fixed. Predictions must stay fixed.
Locate the changed residual and recompute the numerator and denominator
from the original rows. For two observed atoms with force weights 3 and
0, the weighted test denominator is 3 × (3 + 0) = 9. The corresponding
training loss counts all six selected components.

## Test what survives the handoff

For compatibility, use an original checkpoint and its reference outputs.
During transfer, verify inherited values and neighborhood semantics
before calibration and the first update.

For restart, let uninterrupted and resumed runs select their own next
batch. Compare sample identities, random transforms, gradients and
updated state. Supplying the same batch to both can hide a broken sampler.

For session reuse, swap atom ownership without changing row counts.
Compare by atom identity with fresh evaluations. Include an empty
partition when testing collective communication.

For distribution changes, exercise the final installed artifact outside
the checkout with its declared dependencies. For deployment changes,
compare a frozen program with its source on
the same task and inputs. Check the actual client against that same
program, including unit conversions. Measure errors against labels
separately. For a failed write, reopen the prior artifact.

For CI changes, verify that every required case runs on its intended
artifact and resource class. Measure queueing, setup and execution
separately. Compare the critical path and resource use before and after
rescheduling the same work.

## Measure equal work

Match hardware, precision, inputs, requested outputs, derivatives and
communication. Verify numerical agreement and trace the implementation
before timing. Separate startup, compilation and warm-up from steady
state. Interleave repeated runs without profiling, synchronize at timing
boundaries and include rebuilds and the slowest rank in complete steps.

Keep raw measurements. Report repetitions, median, variation, tail
latency, throughput and peak memory as relevant. A faster kernel alone
cannot establish a faster step. Differences within baseline variation
leave a speedup unproven.
