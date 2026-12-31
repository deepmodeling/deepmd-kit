---
name: design-principles
description: Choose where a DeePMD-kit rule belongs and weigh correctness, performance and simplicity.
---

# Design principles

## Derive the rule from the result

Start with the user's operation and the physical quantity or state it must
produce. Identify the inputs that determine the result, the invariants
that must hold and the conditions under which the behavior changes. Trace
an ordinary case and a boundary case through every affected entry point.

Find the first decision that can violate an invariant. Correct the
representation or control flow there. If several callers interpret the
same fact, give one component responsibility for it. A neighbor search
supplies candidates. The descriptor determines which contribute. The same
selection rule applies wherever that descriptor runs.

## Assign responsibility

In [the Python package](../../../src/python/deepmd/), the CLI parses requests,
configuration resolves them and data readers establish sample identity,
axes and label availability. The model defines the physics and NumPy
reference. Execution binds tensors, evaluates derivatives and selects
kernels. Training owns updates and restart. Metrics define reductions
shared by validation and evaluation.

Inference sessions own live model state. Export records the program and
its inputs. Writers and readers share the format definition. In
[native code](../../../src/cpp/), the API defines the caller's contract,
the runtime manages resources and operators implement the computation.
[Host integrations](../../../src/integrations/) adapt the host's data and
lifetime rules.

Name each concept by its meaning. Distinguish a local atom count from
storage capacity and a task request from the selected weights. Document
units, axes, ownership and validity where they cross a boundary. Keep
independent rules separate even when their implementations look alike.

## Choose the simplest correct implementation

Correctness comes first. Among correct designs, compare the cost of the
complete operation. Prefer algorithms and layouts that avoid work, batch
independent calculations and keep transfers and synchronization out of
repeated steps. Reuse state only while all its dependencies remain valid.
Every rank must agree before any rank omits a collective operation.

For comparable performance, prefer fewer decisions and less mutable state.
Introduce an interface when real callers need different implementations.
Remove redundant conversions, forwarding and obsolete paths together
with their callers. Keep a specialization only when its measured benefit
justifies its maintenance cost.
