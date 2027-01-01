---
name: project-goals
description: Define the scientific, data and compatibility guarantees to preserve when changing or reviewing DeePMD-kit.
---

# Project goals

Researchers can train an atomistic model on their own data, check it
against observations and use it in a simulation. They can trace a result
to the input structure, selected task, model state and physical conditions.

## Keep samples and observables identifiable

Preserve source, frame, atom and query point order, element mapping,
boundary conditions, units and label availability. The same geometry can
represent different charge or spin states. For each named output, keep
the sites that contribute to a sum distinct from those where a prediction
is valid and those with observations. A site excluded from an atomic energy
sum can still feel a force.

Read DeePMD NPY and conforming LMDB datasets directly. Standalone
`dp test` evaluates every original frame of each selected source once,
in order, regardless of training repetitions. A measured zero counts.
A missing label contributes neither an error nor a count. Changing batch
boundaries preserves the totals and denominators of reported metrics.

## Preserve the physics across implementations

For identical tasks and inputs, supported implementations agree within
the accuracy of the selected precision and physical approximations.
Preserve symmetries, neighborhood rules and reference states. Forces are
negative coordinate gradients of total energy. Virials include the
response to deforming positions and cell together. Training through
either response requires its derivatives with respect to participating
parameters. Reject unsupported requests explicitly. Never substitute
finite differences for a requested exact derivative.

Return results in the client's order and units. Across partitions, return
each contribution to its owner exactly once, including contributions
through remote features. Apply forces once, after all ranks
accept the required results and exchanges. A rejected attempt leaves host
forces unchanged. If a failure makes the state of a host write uncertain,
stop the simulation.

## Preserve model identity and training progress

Accept the core model, task, data and training sections of ordinary
v3 `pt-expt` `input.json` files unchanged. Report unsupported settings.
Restore the effective model definition and statistics saved in the source.
Supported v3 `pt-expt` `.pt` files work directly for prediction, `dp test`,
fine-tuning and freezing. Initialization and fine-tuning start fresh
optimization. A frozen `.pt2` runs its declared deployment entries only.
Keep the `.pt` to transfer weights or freeze again. Deployment packages
carry no cross-version compatibility guarantee.

A shared parameter has one optimizer state. An inactive parameter stays
untouched even when an active parameter with zero gradient would change.
A skipped update consumes its batch without advancing the learning rate
or weight average.

Restart requires a full v4 checkpoint. With unchanged data, settings and
rank count, restore the random state and resume at the next unconsumed
batch. Prefetched work may have advanced its own random streams beyond
the committed position. Under deterministic execution the next
update matches uninterrupted training. If the rank count changes, retain
model and optimizer state and schedule progress, reset sampling and tell
the user. A failed save preserves the last usable checkpoint.
