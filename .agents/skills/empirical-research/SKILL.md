---
name: empirical-research
description: Design discriminating experiments for DeePMD-kit correctness, compatibility and performance claims.
---

# Empirical research

## Isolate the cause

State the expected result, a plausible alternative explanation and an
observation that distinguishes them. Record the revision, loaded package
and libraries, device, precision, model, inputs and random seeds. Verify
that the intended path ran. Reduce the case until removing another
condition loses the failure. Vary one condition at a time.

Reproduce a defect before correcting it. Repeat it and a nearby control through
the affected user entry point with matching code, libraries and plugins.
For a reuse failure, compare a sequence of changing inputs with fresh
sessions at the same inputs. For distributed work, compare ranks and
their collective order across repeated steps, including a change confined
to one rank.

## Choose an independent reference

Derive the check from the physical definition or the consumer's contract.
Forces follow the negative energy gradient. Vary the centered difference
step to separate truncation error from cancellation. Keep the contributing
neighbors and physical branch fixed on both sides. Test distance ties,
capacity limits and cutoff crossings separately against the model's
selection and continuity rules.

For a virial, strain the cell at fixed fractional coordinates. For force
training, perturb a weight that affects the loss. Set tolerances from
precision and reference error. Report the worst sample, component and
error with units.

Compare predictions from a saved checkpoint with results recorded
when it was written. Match the task, physical inputs, atom order and
the client's neighbor construction. The [hybrid checkpoint](../../../tests/cases/reference/pt_expt/README.md)
written by `pt_expt` tests distances on both sides of a component cutoff.
For fine-tuning, verify the transferred parameters before the first
update and exercise a training step with the target data.

For restart, let both runs select their own next batch and compare
sample identities, outputs, gradients and updated state.
Agreement between paths that share a kernel establishes consistency within
that comparison. An independent check is needed to establish accuracy.

## Measure equal work

Match hardware, software, weights, batch, geometry, communication and
requested outputs. Check predictions and required gradients first. Trace
the executed path and profile the limiting work. Remove instrumentation
for timing. Separate startup, compilation and warm-up. Interleave repeated
runs, synchronize at measurement boundaries and include rebuilds in full
steps. Distributed timing includes the slowest rank.

Retain raw measurements. Report repetitions, median, variation, tail
latency, throughput and peak allocated and reserved memory. Distinguish
kernel timings from complete steps. A difference within baseline variation
leaves a speedup unproven.

## Keep evidence that distinguishes failures

Retain a test when its removal would leave a credible failure undetected.
Prefer a deterministic public operation and an independent assertion.
Combine equivalent cases and keep distinct failure modes. Verify test
collection, skips, device use and actual outputs. Report what the evidence
establishes, any conflicting observations and what remains unverified.
