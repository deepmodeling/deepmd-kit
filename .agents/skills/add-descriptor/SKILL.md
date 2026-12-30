---
name: add-descriptor
description: Implement or extend a DeePMD-kit descriptor. Trace configuration, neighborhood semantics, NumPy mathematics, trainable PyTorch state, serialization and physical tests.
license: LGPL-3.0-or-later
metadata:
  author: deepmd-kit
---

# Add a descriptor

Start with one model input, a small geometry and the feature the fitting network needs. A descriptor maps the local environment to atomic features. If the feature already exists and only the predicted property changes, extend the fitting network instead.

## Define the neighborhood and outputs

Decide which atoms are centers, which neighbors contribute, how exclusions and vacant slots behave, and how periodic images map to their owners. State the cutoff in Å, smoothing interval, type ordering, feature widths and rotation behavior. A finite count per element and all neighbors inside a cutoff can produce different energies on the same geometry.

Read the [descriptor contract](references/dpmodel-implementation.md) and the nearest implementation in `deepmd/dpmodel/descriptor/`. Use `se_r.py` for type-indexed radial features, `se_e2_a.py` for angular features or `dpa4c.py` for a full neighbor graph. Follow the fitting consumer through `deepmd/dpmodel/atomic_model/` to check which outputs are used.

## Implement and register

1. Define the mathematics in a `NativeOP` subclass of `BaseDescriptor` in `deepmd/dpmodel/descriptor/`. Register its input type with `@BaseDescriptor.register`. Expose the class from the package's `__init__.py`. Keep this import usable with NumPy alone.
1. Declare the input arguments in `deepmd/config/arguments/descriptor/` and register the argument function with `descrpt_args_plugin` in that package's `__init__.py`. Match constructor defaults, accepted aliases and units. Check an omitted value, an explicit override and one invalid combination. The schema and user help come from these arguments.
1. Bind the shared implementation in `deepmd/pt_expt/descriptor/` using the runtime's `BaseDescriptor.register` and `@torch_module`. Import the class in that package's `__init__.py`. Check parameter ownership, dtype, device and sharing after construction and reload. Keep a specialized implementation local to the operation that needs it.
1. Add a usable configuration and the physical definition to `doc/model/`, linking the page from `doc/model/index.rst`. Explain how to choose the parameters and which observables the descriptor supports. Refer to generated input documentation for the full option list.

If this requires a new command, a model-specific training branch or another copy of the same equations, revisit [ownership](../design-principles/SKILL.md).

## Register an external descriptor

For an installed extension, expose its input `type` as the entry point name in the extension's `pyproject.toml`. The named module registers the implementation and argument schema on import.

```toml
[project.entry-points."deepmd.components"]
external = "my_package.descriptor"
```

Use `"type": "external"` in the descriptor input for this example. Verify normalization and model construction in a fresh process without an explicit import of the extension. A test that imports the module first bypasses discovery.

## Verify the implementation

Use the [test patterns](references/test-patterns.md) to select checks for the changed behavior. Start with a small NumPy forward and round trip. Compare the same weights and geometry in PyTorch. Test at least one prediction against an independent calculation or physical identity. Include the gradient of the force loss when forces participate in training.

The following commands exercise the radial example from the repository root. Substitute the corresponding cases for the descriptor being added.

```bash
dp doc-train-input --out-type json_schema
python -m pytest -q source/tests/common/dpmodel/test_descriptor_se_r.py
python -m pytest -q source/tests/pt_expt/descriptor/test_se_r.py -k consistency
```

Check which cases actually ran. A serialization round trip cannot detect a shared error in the formula. A successful forward cannot establish trainability or deployment support.
