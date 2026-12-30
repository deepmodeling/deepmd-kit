---
name: design-principles
description: Choose or review a DeePMD-kit implementation when ownership, API design, code duplication, performance, or extension cost is at stake. Use for refactors, new model components and kernel integration.
---

# Design decisions in DeePMD-kit

Start with the disputed behavior. Trace one real input through all affected
consumers. Identify the earliest point where their requirements genuinely
differ. Share the part before that point. Keep each difference with its owner.

## Find the owner

| Question                                                                                   | Owner                                                                              |
| ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| What does an omitted setting or an explicit override mean?                                 | Configuration resolution. A restored model uses its recorded definition.           |
| Which neighbors count, what features are required and how do atomic contributions combine? | Model and geometry definitions in `dpmodel`.                                       |
| Which tensors train, persist or share identity?                                            | Explicit module construction and the checkpoint boundary.                          |
| Which implementation satisfies this request on this device?                                | Execution and device code, using actual fields, derivatives, precision and layout. |
| Who owns a buffer, a stream or a halo exchange?                                            | The native caller and runtime at their interface.                                  |

Keep NumPy reference execution independent of Torch. Ordinary training and
inference consume the same physical graph. Preserve the graph's information
when lowering to a device layout. Flatten tensor arguments at the boundary
that requires it. Keep device-resident data on the device.

Discover an external component when its name is selected. Check discovery
from a fresh process, with an unrelated component also installed. An import
that initializes every component can silently make a lightweight operation
depend on device libraries.

## Choose the shape of the change

- Identify the incorrect invariant or duplicated decision. Fix it once and
  remove the conflicting implementation. A real input constraint belongs
  at its boundary. Repeated caller checks usually indicate misplaced ownership.
- Express meaningful options at construction. Preserve distinctions such as
  missing versus zero labels and omitted versus explicitly disabled bridging.
  Resolve a named component once. Keep string dispatch out of repeated calls.
  Match tasks by their resolved identities across data and model definitions.
  A shared alias can identify different tasks in two files.
- Prefer a small explicit function to forwarding layers or a speculative
  plugin hierarchy. Introduce an interface when actual consumers vary along
  that dimension. Use the next real component as the design test.
- Keep the public contract at the edge. Retire redundant internals and update
  their tests and callers together. Resolve stored names at the checkpoint
  boundary. Bind shared parameters and optimizer roles by object identity
  so a module rename cannot redirect an update.
- Choose the simplest implementation that meets measured performance needs.
  Preserve parallelism, fusion and reuse. Isolate a justified specialization
  behind the same numerical contract and document its preconditions.

## Review by changing one thing

For a new scalar property, identify the existing feature, reduction and loss
that can be reused. A distinct output head should not require edits to the
trainer, freezer and device selector. A grid-density task genuinely changes
the centers at which predictions are made. Put that geometry at graph
construction and keep the training loop general.

For a new device kernel, ask what works if only that operator is available.
A device can accelerate energy without supporting the derivatives of a force
loss. Check the requested operation when selecting an implementation.
Avoid a device whitelist in every model.

## Leave a coherent result

Place related definitions and helpers together. Use names that describe
their role. Delete abandoned branches, duplicate registration, dead imports
and revision labels introduced by the change. Preserve important derivations.
Explain a non-obvious ordering, numerical assumption or shape in a declarative
comment. Keep user instructions concise and free of implementation history.

In review, lead with the most consequential demonstrated failure, its
trigger, user impact and source location. Separate verified defects from
optional simplifications. A smaller diff alone does not justify a second path.
