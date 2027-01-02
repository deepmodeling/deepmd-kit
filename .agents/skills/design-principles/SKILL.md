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
which contribute. In an ordinary ranked neighborhood with one slot,
the closest candidate fills it. If the model excludes this pair, the
slot stays empty. Filtering before ranking would admit a more distant
neighbor and change the result. Check both the selected index and the
active mask when replacing the search.

## Give each fact one definition and each state one owner

Keep the definitions of atomic configurations, quantity axes, units
and validity independent of file formats. Each task identifies the
reference columns it needs. In [the Python package](../../../src/python/deepmd/),
`data` reads the selected frames and columns and preserves source
identities. `metrics` aligns observations and reduces errors. Derive help
and reference material from each component's option declarations. Keep
operating instructions in [skills/](../../../skills/).

Write physical equations once in `dpmodel` using the Python Array API.
PyTorch modules own parameters and persistent buffers. Share parameters
by identity. Keep task conditions and geometry local to their use.
`checkpoint` restores the saved definition and state. The calling operation
selects the task and decides what to transfer or recalibrate.

Training, prediction from source weights and freezing use the same
physical equations. The caller specifies outputs and any further
differentiation. The model selects the computation once. `execution`
binds geometry, derivatives, communication and kernels to that choice.
A replacement must preserve all requested intermediate values and
derivatives. Trace the actual call through Python and any native
implementation it uses. For deployment, also check which entry was
packaged and which one the client loaded.

`train` records consumed batches independently of prefetched work.
`infer` owns prediction sessions. `deploy` freezes an isolated model.
Its loader uses declared entries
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
parameters and returns. Document public APIs in NumPy style, including axes,
units, dtype, device and ownership where relevant. Explain non-obvious
formulas, shape changes and constraints in concise, present-tense comments. Omit development history.
