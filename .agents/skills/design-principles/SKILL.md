---
name: design-principles
description: Locate the owner of a DeePMD-kit rule and decide what to share, specialize or remove.
---

# Design principles

Trace a real command or API call to its observable result. Compare an
ordinary input with one that needs different behavior. Find where the
meaning changes, who owns the state and how long it must remain valid.

## Put the rule with its owner

Follow the input through the relevant modules in [deepmd](../../../src/python/deepmd/).

- `cli/` parses commands. `config/` resolves external syntax and presets
  using component definitions. `data/` reads, samples and batches frames
  with their conditions and label availability.
- `dpmodel/` defines the physics, outputs and NumPy reference. Keep it
  usable without PyTorch. `execution/` binds PyTorch parameters and buffers
  and implements derivatives, compilation and kernels. The neighbor search
  supplies candidates. The descriptor decides which ones contribute.
- `pretrained/` locates named models. `execution/checkpoint.py` reads a
  checkpoint and selects its task. `train/` owns objectives, updates and
  restart. `metrics/` defines errors and effective counts for full
  validation and `dp test`. `evaluation/` selects labels, evaluates
  datasets and writes reports.
- In `infer/`, `api/` adapts user inputs and results, `session/` holds
  model state and `graph/` prepares inputs and manages replay. `export/`
  freezes and packages a model. Both workflows share the
  [archive code](../../../src/python/deepmd/execution/programs/archive.py)
  for `.pte` and `.pt2`. Keep record inspection independent of training
  and compilation.

For a new scalar property, check the [property head](../../../src/python/deepmd/dpmodel/fitting/property_fitting.py)
for the label, width and reduction. A different readout can reuse the
features and training loop. A grid density also changes the evaluation
points. Keep that distinction in the geometry and model.

## Decide what to share

If a change to one physical convention would require two callers to change
together, define it once and remove the duplicate branches. Keep similar
calculations separate when their rules evolve independently. Introduce an
interface only for concrete differences between real consumers. Remove
redundant state, forwarding and switches first. For equivalent behavior,
speed, clarity and extensibility, prefer less code in the finished design.

Favor better algorithms, memory layout, batching and parallelism. Prepare
the execution plan before the hot loop. Let each resource owner decide
when a change in weights, buffers, topology or stream invalidates reuse.
Isolate device-specific code where measurements justify it. Preserve the
numerical contract, including the derivatives the workload requires.

Keep Python adapters in `deepmd.integrations` and host code such as LAMMPS
in `src/integrations/`. In `src/cpp/`, `api/` exposes the C and C++ interfaces,
`runtime/` manages programs and resources, and `ops/` groups numerical
implementations by function. Keep PyTorch-independent implementations in
`ops/core/` and PyTorch-specific operators and bindings in `ops/torch/`.
See the [native build guide](../../../doc/development/cmake.md) for targets.
Use `cpu/` for CPU code, `gpu/nv/` for NVIDIA code and `gpu/shared/` for
kernels used across GPU vendors. Check the target and registered
implementation before selecting a kernel. PyTorch uses the `cuda` device
type for ROCm as well.

## Complete the change

Repair the underlying representation or control flow. Update callers,
documentation and tests together. Remove obsolete internal paths even
when old tests relied on them. Group code by responsibility and keep
names and abstraction levels consistent. Use formal English for code,
comments and documentation. Explain current mathematics, dimensions,
precision and ownership where they affect the result. Omit revision history.
