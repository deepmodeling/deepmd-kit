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
axes and label availability. Models in `dpmodel` define the physical
equations using the Python Array API and specify how outputs depend on
one another. NumPy provides reference calculations. DeePMD-kit 4 uses
PyTorch for training and checkpoint inference.

A caller requests observables. Execution binds the inputs, derivatives
and kernels needed to produce them. A force request needs an energy
derivative even when the caller omits the energy from the outputs.
Training owns updates and restart. Metrics define reductions shared
by validation and evaluation. Keep the model definition independent of
runtime selection. Execution implements the model contract, and clients
depend on the public API.

Export fixes the program and its tensor layout. Writers and readers share
the format definition. An inference session owns the weights, buffers and
bindings it can reuse across calls. Each call supplies its own geometry,
conditions and output request. In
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
