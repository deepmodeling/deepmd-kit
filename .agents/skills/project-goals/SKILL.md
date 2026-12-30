---
name: project-goals
description: Define success and assess readiness for a DeePMD-kit change, release or review. Select the affected scientific, user, checkpoint, performance and maintenance outcomes and the evidence each needs.
---

# Project goals for DeePMD-kit

A scientist can train, resume, adapt and deploy the same model with
predictable physical meaning. A developer can change a model or device
implementation without rewriting unrelated workflows.

## Scope the decision

Identify the real user operation, supported inputs, intended change and
invariants. Name the reference implementation, released artifact, physical
identity or independent calculation that can judge each disputed result.
Use the applicable rows below. Keep unrelated validation out of the task.

| Area                     | Observable success                                                                           | Evidence that can distinguish a failure                                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Inputs and presets       | Defaults, explicit overrides, units and selected tasks have the intended meaning.            | Resolve a real input, including an explicit zero, empty list or disabled option where relevant. Check the constructed model.                   |
| Data and evaluation      | Ordering, ownership, missing labels and per-frame normalization survive batching.            | Compare individual and mixed frames with different sizes. Check output order, valid counts and denominators.                                   |
| Graphs and models        | Physical neighborhoods and requested observables survive changes to graph storage.           | Use hand-checkable neighbors or an independent reference. Exercise a relevant cutoff, vacancy, exclusion, image tie or empty partition.        |
| Derivatives              | The selected energy, force, virial, magnetic response or curvature is physically consistent. | Check a directional energy or stress derivative. For force training, also check parameter gradients through the force term.                    |
| Training and checkpoints | The same data and training state produce the same next update.                               | Resume a real checkpoint and compare the consumed batch, task, gradients, new weights and relevant optimizer state with an uninterrupted step. |
| Export and deployment    | Each supported consumer gets the declared fields, shape, order, precision and layout.        | Reload the actual artifact in the affected consumer, including changed atom counts or strides when relevant.                                   |
| Performance              | The intended path improves the target workload without hiding costs on other affected paths. | Compare matched runs. Separate startup, steady state, slow steps and peak memory. Include the unaffected fast path if dispatch changes.        |
| Extensibility            | A local addition stays local.                                                                | Trace a normal new head or device operator. Identify any unrelated framework changes it would force.                                           |

## Check model compatibility

For each affected model, load an original `pt_expt` checkpoint directly in
a clean installation. Check its producer and saved state. Legacy PT files
share the `.pt` suffix but fall outside the [compatibility contract](../../../doc/troubleshooting/model-compatability.md).
Use portable weights for NumPy reference predictions and a complete training
checkpoint for restart. Freeze the same weights for the target environment.

When changing parameter structure, check names on disk, persistent buffers,
shared parameter identity, element and expert order, trainability and
optimizer group membership and order. Resolve these before sharding. Restore the
state the source actually recorded, including inactive slots, scheduler,
scaler, moving averages and consumed sample positions when present.
When changing the type map, compare prior rows by element and preserve
the table actually stored in the checkpoint. Use a probe that distinguishes
the archived prior from a regenerated one. Equal predictions alone cannot
establish successful restart.

## Decide readiness

Use the project's existing numerical tolerances, physical error budgets
and measured variability. If none applies, justify a criterion from the
observable and reference precision before comparing candidates. Do not
invent a speed target, relax a threshold after seeing the result or treat
a skipped device path as a pass.

State which outcomes passed, which failed and which remain unverified.
Recommend the smallest next check that could change a decision. Escalate
a proposed change in scientific or compatibility scope to the maintainer.
