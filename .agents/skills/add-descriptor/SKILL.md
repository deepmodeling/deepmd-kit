---
name: add-descriptor
description: Implement or extend a DeePMD-kit descriptor. Trace configuration, neighborhood semantics, NumPy mathematics, trainable PyTorch state, serialization and physical tests.
license: LGPL-3.0-or-later
metadata:
  author: deepmd-kit
---

# Add a descriptor

Start with a small geometry, a model input and the feature the fitting network needs. If the descriptor already produces that feature, consider changing the [readout](../../../doc/development/create-a-model.md) alone.

## Define the neighborhood and outputs

Decide which atoms are centers, how periodic images map to their owners and how exclusions and vacant slots affect the result. Specify the cutoff in Å, smoothing interval, type order, feature widths and rotation behavior. A per-element quota can exclude neighbors that lie inside the cutoff.

Read the [descriptor contract](references/dpmodel-implementation.md) and follow a matching input from `examples/water/` into `deepmd/dpmodel/descriptor/`. Use `se_r.py` for radial features, `se_e2_a.py` for angular features or `dpa4c.py` for a full cutoff graph. Check which fields the atomic model passes to the fitting network.

## Implement a built-in descriptor

1. Define the shared equations on a `BaseDescriptor` subclass. Register the canonical type once with `@BaseDescriptor.register` in `deepmd/dpmodel/descriptor/` and expose the class from that package. Define any aliases in `DESCRIPTOR_TYPE_ALIASES` in `deepmd/config/model.py`. Keep the NumPy calculation usable without PyTorch.
1. Declare the arguments in `deepmd/config/arguments/descriptor/`. Register the argument function with `descrpt_args_plugin` in that package's `__init__.py`, using the same aliases. Check names, aliases, units and defaults against the constructor. Compare an omitted value with an explicit override and verify that invalid combinations fail.
1. Bind the shared definition to a PyTorch class of the same name through `_MODULES` in `deepmd/model/descriptor/__init__.py`. Reuse `DescriptorModule` directly or through a family base such as `SECommon`. Keep the input type registration on the shared class. Verify that the constructed module owns the intended parameters and buffers.
1. Give a usable configuration and its physical interpretation in `doc/model/`. Link the page from `doc/model/index.rst` and refer to the generated input reference for the full option list.

If this requires a new command, a descriptor-specific training branch or another copy of the equations, revisit [ownership](../design-principles/SKILL.md).

## Package an external descriptor

Use the [external component example](../../../doc/development/create-a-model.md#package-an-external-component). The `deepmd.components` entry point name must match the input type. Test normalization, construction and reload in a fresh process without importing the extension first. An explicit import bypasses discovery. Check that the saved record selects the extension again.

## Verify the implementation

Use the [test patterns](references/test-patterns.md) to select checks for the changed behavior. Start with a small NumPy forward and round trip. Compare the same weights and geometry in PyTorch. Test at least one prediction against an independent calculation or physical identity. Include the gradient of the force loss when forces participate in training.

The following commands exercise the [radial descriptor](../../../examples/water/se_e2_r/input.json) from the repository root. Substitute the corresponding cases for the descriptor being added.

```bash
dp doc-train-input --out-type json_schema
python -m pytest -q source/tests/common/dpmodel/test_descriptor_se_r.py
python -m pytest -q source/tests/production/descriptor/test_se_r.py -k consistency
```

Check which cases actually ran. A serialization round trip cannot detect a shared error in the formula. A successful forward cannot establish trainability or deployment support.
