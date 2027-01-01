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
A missing optional label contributes neither an error nor a count.
Identify the source and quantity when a required reference is missing.
Changing batch boundaries preserves totals and denominators.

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

For supported training operations, accept the model, task, data and
training sections of ordinary v3 `pt-expt` JSON inputs unchanged. Report
unsupported settings. Supported v3 `pt-expt` `.pt` files work directly for
prediction, `dp test`, initialization, fine-tuning and freezing. Restore
the effective model definition and statistics. Initialization and
fine-tuning start fresh optimization.

Apply deterministic distance tie breaking when selecting neighbors and
choose particle mesh Ewald grids per frame for both old and new weights.
Results can differ from v3 at exact ties or when v3 used the largest grid
in a mixed batch.

A frozen `.pt2` runs only declared entries supported by the environment.
Keep the `.pt` to transfer weights or freeze again. Deployment packages
carry no cross-version compatibility guarantee.

A shared parameter has one optimizer state. Inactive rows retain their
values and optimizer state even when an active row with zero gradient
would change. A skipped update consumes its batch. Only successful
updates advance the learning rate schedule and exponential moving
average of weights.

Restart requires a full v4 checkpoint. With unchanged data, settings and
rank count, restore the random state and resume at the next unconsumed
batch. Prefetched work may have advanced its own random streams beyond
the committed position. Under deterministic execution the next
update matches uninterrupted training. If the rank count changes, retain
the model, optimizer state, schedule progress, training budget, epoch
length and task probabilities. Repartition the state and restart sampling.
Warn that frames may repeat. A failed save preserves the last usable checkpoint.
