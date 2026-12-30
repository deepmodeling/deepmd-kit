# Develop a model component

Begin with a small training input and a prediction you can check
independently. Decide which part of the model changes.

- For a different representation of the local environment, implement a
  descriptor. See `DescrptSeA` in `deepmd/dpmodel/descriptor/se_e2_a.py`.
- For a different mapping from features to per-atom outputs, start with
  `PropertyFittingNet` in `deepmd/dpmodel/fitting/property_fitting.py`.
  Check whether the existing [property fitting options](../model/train-fitting-property.md)
  already express the target.
- For a different physical composition, inspect the atomic models in
  `deepmd/dpmodel/atomic_model/` and how `deepmd/dpmodel/model/` reduces
  atomic contributions and defines derivatives.

## Share the model definition

Write model mathematics with the Array API in `deepmd.dpmodel`. Keep the
NumPy reference importable without PyTorch. Define the component's inputs,
outputs, units and handling of padding or exclusions. Follow the
[precision conventions](../model/precision.md) for parameters and outputs.

For a descriptor, register the class with `BaseDescriptor.register` in the
reference implementation and the corresponding PyTorch class with the
PyTorch descriptor registry. The two classes share the same input type.
For example, compare the `se_e2_a` registrations in
`deepmd/dpmodel/descriptor/se_e2_a.py` and
`deepmd/pt_expt/descriptor/se_e2_a.py`. The latter uses `torch_module` to
reuse the descriptor definition and supplies the optimized evaluation of
compressed features.

Implement `call_graph` on the shared descriptor. It reads a `NeighborGraph`
and returns `GraphFeatures` for the fitting network. Define which neighbors
the model needs independently of how they are found. For example, SE-A
uses per-species slots, DPA4 uses every neighbor within the cutoff and
Uni-Mol needs a complete molecule. For a bounded neighborhood, test both
a missing neighbor and a count above the selection limit.

Keep device-specific operators in the PyTorch implementation. If a model
uses a custom operator, test its derivatives as well as its forward
evaluation. Force training can require a second derivative. For native
deployment, make any external operator libraries available through
{envvar}`DP_PLUGIN_PATH`.

Implement `serialize` and `deserialize` for a portable representation of
the model definition and weights. Preserve parameter names, type order,
persistent buffers and shared parameters across checkpoint reloads.

## Register input options

Register a descriptor schema using the same type name as the component.
A schema function returns its arguments without constructing a model.

```python
from dargs import Argument

from deepmd.utils.argcheck import descrpt_args_plugin


@descrpt_args_plugin.register("example_descriptor")
def descriptor_args() -> list[Argument]:
    """Describe the example descriptor's input fields."""
    return [Argument("rcut", float, doc="Cutoff radius in angstroms.")]
```

For built-in descriptors, see `deepmd/config/arguments/descriptor/` for
argument definitions and registration. Check normalization with omitted
options and explicit overrides, and inspect the generated input reference.

## Package an external component

In a separately distributed package, expose a registration module in
`pyproject.toml`. The entry point name matches the component's `type` in
the input.

```toml
[project.entry-points."deepmd.components"]
example_descriptor = "my_package.registration"
```

Importing `my_package.registration` must register both the component and
its argument schema. Install the package in the same environment as
DeePMD-kit. An input selecting `"type": "example_descriptor"` loads the
registration module before validation.

## Verify the implementation

Compare NumPy and PyTorch predictions for the same weights and inputs.
Check permutation, translation and rotation behavior according to the
physical quantity. For an energy model, compare forces with negative energy
derivatives and verify the parameter gradients through a force loss.
The suites in `source/tests/universal/` and `source/tests/consistent/`
contain examples.

For a trainable component, compare a resumed step with uninterrupted
training. Test each supported deployment format by reloading it and
evaluating the same system through the public interface. Include a change
in atom count or a neighbor-list rebuild when relevant.
