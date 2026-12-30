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

For a built-in descriptor, register the input type on the shared class
with `BaseDescriptor.register` from `deepmd.dpmodel.descriptor`. Export
the class from that package. Define aliases in `DESCRIPTOR_TYPE_ALIASES`
in `deepmd/config/model.py` so the registry and argument schema share
the same names. For example, `DescrptSeA` accepts `se_e2_a` and `se_a`.

Implement `call_graph` on the shared descriptor. It reads a `NeighborGraph`
and returns `GraphFeatures` for the fitting network. Define which neighbors
the model needs independently of how they are found. For example, SE-A
uses per-species slots, DPA4 uses every neighbor within the cutoff and
Uni-Mol needs a complete molecule. For a bounded neighborhood, test both
a missing neighbor and a count above the selection limit.

For a new readout, declare the output shape and reduction in `output_def`.
For example, a scalar averaged over valid atoms can use `PropertyFittingNet`
with `task_dim=1`, `intensive=True` and `property_name` set to the label name.
The existing property loss uses that label.

## Bind trainable state

Use `set_parameter` and `set_buffer` from `deepmd.dpmodel.binding` to
distinguish weights from arrays such as input statistics. Construct shared
network layers with `layers(self)`. See `deepmd/dpmodel/descriptor/se.py`
for the embedding networks and their normalization buffers.

Map the shared class to its PyTorch module in
`deepmd/model/descriptor/__init__.py`. Use the same class name in both
modules. For example, `DescrptSeA` in `deepmd/model/descriptor/se_e2_a.py`
combines `SECommon` with the shared descriptor. It inherits the graph
calculation and uses PyTorch operators for tabulated embeddings.

Implement `serialize` and `deserialize` for a portable representation of
the model definition and weights. Preserve parameter names, type order,
persistent buffers and shared parameters across checkpoint reloads.

## Add a device implementation

For an existing operator, register the device kernel against its PyTorch
schema. See `source/op/pt/` for native implementations and `deepmd/kernels/`
for Python bindings. Check the forward calculation and the derivatives
needed by each task. Force training can require a second derivative.
For native deployment, make any external operator libraries available
through {envvar}`DP_PLUGIN_PATH`.

## Register input options

Register the descriptor arguments with `descrpt_args_plugin` under the
same type name as the component. For built-in descriptors, see
`deepmd/config/arguments/descriptor/`. A schema function describes the
arguments without constructing a model. Check omitted options and explicit
overrides against the [generated input reference](../train/train-input.rst)
or run `dp doc-train-input --out-type json_schema`.

## Package an external component

In a separately distributed package, expose a registration module in
`pyproject.toml`. The entry point name matches the component's `type` in
the input.

```toml
[project.entry-points."deepmd.components"]
example_descriptor = "my_package.registration"
```

For example, `my_package/registration.py` can register a PyTorch
descriptor that reuses the SE-A calculation and schema while retaining
its own type in saved models.

```python
from deepmd.model.descriptor import BaseDescriptor, DescrptSeA
from deepmd.utils.argcheck import descrpt_args_plugin, descrpt_se_a_args


@BaseDescriptor.register("example_descriptor")
class ExampleDescriptor(DescrptSeA):
    def serialize(self) -> dict:
        return {**super().serialize(), "type": "example_descriptor"}


descrpt_args_plugin.register("example_descriptor")(descrpt_se_a_args)
```

Install the package in the same environment as DeePMD-kit. In a fresh
process, select `"type": "example_descriptor"` in an SE-A input. The
registration module loads before validation. See
`source/tests/production/test_plugin.py` for discovery and reload checks.

## Verify the implementation

Compare NumPy and PyTorch predictions for the same weights and inputs.
Check permutation, translation and rotation behavior according to the
physical quantity. For an energy model, compare forces with negative energy
derivatives and verify the parameter gradients through a force loss.
For SE-A, start with the following tests from the repository root.

```bash
python -m pytest -q source/tests/common/dpmodel/test_descriptor_se_e2_a.py
python -m pytest -q source/tests/production/descriptor/test_se_e2_a.py -k consistency
```

See `source/tests/universal/` for physical checks and `source/tests/reference/`
for independent reference cases.

For a trainable component, compare a resumed step with uninterrupted
training. Test each supported deployment format by reloading it and
evaluating the same system through the public interface. Include a change
in atom count or a neighbor-list rebuild when relevant.
