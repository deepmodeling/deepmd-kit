---
name: design-principles
description: Design or review DeePMD-kit changes by locating the owner of each rule and weighing correctness, performance and simplicity.
---

# Design principles

## Find the decision that determines the result

Start with the observable or state the user needs. Trace its inputs and
find the first decision that can violate the required behavior. Correct
the rule, representation or control flow there for all affected callers.
Do not patch over the defect with flags, wrappers or silent fallbacks.
Check input and runtime constraints where the relevant facts become known.

For example, geometry supplies candidate neighbors. The model determines
which contribute. With one slot, excluding the nearest neighbor before
selection admits the next neighbor. Masking it afterwards leaves an empty
slot. A faster search must preserve the model's choice.

## Give each fact one definition and each state one owner

In [the Python package](../../../src/python/deepmd/), `structures`
describes atomic configurations. `quantities` defines the axes, units
and availability of values. `data` reads the selected frames and columns
and preserves source identities. `metrics` aligns observations and reduces errors. Each component
declares its own options. Derive help and reference material from those
declarations. Keep operating instructions in [skills/](../../../skills/).

Write physical equations once in `dpmodel` using the Python Array API.
PyTorch modules own parameters and persistent buffers. Share parameters
by identity. Keep task conditions and geometry local to their use.
`checkpoint` restores the saved definition and state. The calling operation
selects the task and decides what to transfer or recalibrate.

Training, prediction from source weights and freezing share a model
definition. The caller specifies outputs and any further differentiation.
`execution` binds the required geometry, derivatives, communication and
kernels. Keep device selection, compilation and host protocols independent.
A new kernel for an existing operation should leave the model, loss and
host unchanged. Check the device implementation under `src/cpp/ops/device/`,
its binding in `execution.kernels`, and the target entry in `deploy` when
tracing coverage from source to simulation.

`train` owns sampling and progress. `infer` owns prediction sessions.
`deploy` freezes an isolated model. Its loader uses declared entries
without rebuilding the model or compiling code. Native clients share one C ABI,
with a thin C++ header. Adapters translate host units, atom identities
and ownership. The host advances time.

## Keep the implementation small and fast

Correctness is a prerequisite. Compare complete operations at equal
accuracy. Eliminate unnecessary work first, batch independent work and
keep tensors on device. Account for hidden copies and synchronization.
Reuse a buffer only after its last reader finishes. Recheck mappings when
atoms migrate even if shapes and addresses stay fixed.

For comparable performance, prefer fewer decisions, layers and mutable
objects. Group related definitions by purpose. Use small functions with
direct calls until a real variation needs an interface. Update all callers
and remove superseded paths together. Keep a performance specialization
only when measurements justify the maintenance cost.

Review module paths, public imports, call sites and job names together.
Use names that identify each responsibility. Distinguish atom count from
slot capacity, source frame indices from request order, and execution
targets from output buffers. Use parallel names for parallel roles.
If a name needs a paragraph of explanation, check whether the code
combines responsibilities that change independently.

Write identifiers, comments and examples in English. Annotate Python
parameters and returns. Document public APIs in NumPy style, including axes, units, dtype, device and
ownership where relevant. Explain non-obvious formulas, shape changes and
constraints in concise, present-tense comments. Omit development history.
