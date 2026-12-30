---
name: design-principles
description: Locate the owner of a DeePMD-kit rule and decide what to share, specialize or remove.
---

# Design principles

Trace a real command or API call to its observable result. Compare an
ordinary input with one that needs different behavior. Find where the
meaning changes, who owns the state and how long it must remain valid.

## Put the rule with its owner

Follow the input through the relevant modules in `python/deepmd/`.

- `cli/` parses commands, `config/` resolves inputs and `data/` supplies
  batches with label availability.
- `dpmodel/` defines the physics, outputs and independent NumPy reference.
  `execution/` binds PyTorch state, derivatives, compilation and kernels.
- `checkpoint.py` reads weights and selects a task. `train/` owns updates
  and restart. `evaluation/` aggregates errors. `infer/` runs predictions
  and `export/` produces deployment programs.

For a new scalar property, check the [property head](../../../python/deepmd/dpmodel/fitting/property_fitting.py)
for the label, width and reduction. A different readout can reuse the
features and training loop. A grid density also changes the evaluation
points. Keep that distinction in the geometry and model.

## Decide what to share

If changing one physical convention requires two callers to change together,
define it once. Keep similar calculations separate when their rules evolve
independently. Extract an interface for concrete differences between real
consumers. Remove redundant state, branches, forwarding and switches first.

Favor better algorithms, memory layout, batching and parallelism. Isolate
device-specific code where measurements justify it. Preserve the same
numerical contract, including the derivatives the workload requires.
For equivalent behavior, speed, clarity and extensibility, prefer less
code in the finished design.

Native operators belong in `cpp/ops/`, runtime resources in `cpp/runtime/`
and public C and C++ entry points in `cpp/api/`. Keep Python adapters in
`deepmd.integrations` and host code such as LAMMPS in the top-level
`integrations/`. Group numerical implementations by function. Keep
CPU code in `cpu/`, NVIDIA-specific code in `gpu/nv/` and kernels
used across GPU vendors in `gpu/shared/`. Check the runtime and the
registered operator before selecting a vendor implementation. PyTorch
uses the `cuda` device type for ROCm as well.

## Complete the change

Repair the underlying representation or control flow. Update callers,
documentation and tests together. Remove obsolete internal paths even
when old tests relied on them. Group code by responsibility and keep
names and abstraction levels consistent. Use formal English for code,
comments and documentation. Explain current mathematics, dimensions,
precision and ownership where they affect the result. Omit revision history.
