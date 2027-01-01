# Develop a model component

Start with the quantity that should change. The [water example](../../examples/quickstart/dpa4c.json)
uses [DPA4C](../model/representations/dpa4c.md) to represent each local environment.
The energy head maps the resulting features to atomic energies. Changing
the features can leave the head, energy reduction, derivatives and training
loop intact.

If the features already express the information you need, check the
[fitting options](../model/outputs/property.md) first. For example,
a scalar averaged over valid atoms can use the property head with
`task_dim` set to 1 and `intensive` enabled. A distinct head declares its shape
and reduction in `output_def`. See `PropertyFittingNet` in
`src/python/deepmd/dpmodel/fitting/property_fitting.py`.

## Follow one calculation

`dpmodel.build` takes the model section of a training input. A named
model returns `TaskModels` with its declared task order and shared
parameters. An ordinary model returns one module. See `dpmodel/builder.py`
for construction, `dpmodel/composition.py` for the output models and
`dpmodel/atomic_model/` for the terms contributing to each total.

The model declares its quantities, their axes and the responses that
follow from differentiating them. `execution.bind` prepares one
request for a target device and input layout. For example, a loss
on forces requires the coordinate derivative of the energy and its
derivative with respect to the participating parameters. See the
[live model example](#test-a-compiler-on-a-live-model) below.

## Add a built-in descriptor

Follow the [explicit DPA4C input](../../examples/quickstart/dpa4c_explicit.json)
from `model.descriptor.type` to the energy head. Python source paths in this
section are relative to `src/python/deepmd/`.

1. Use `DescrptDPA4C` in `dpmodel/descriptor/dpa4c.py` as a guide. Register
   the canonical name with `BaseDescriptor.register` and import the class
   in the package's `__init__.py`. Define aliases once in
   `DESCRIPTOR_TYPE_ALIASES` in `components.py`. When registering the
   argument function with `descriptor_fields.register` in
   `dpmodel/options/descriptor/__init__.py`, pass the same tuple as
   `alias`. Check defaults, explicit overrides and
   invalid combinations against the [generated input reference](../train/train-input.rst).
1. Implement the contract of `BaseDescriptor` and `DescriptorOp` in
   `dpmodel/descriptor/`. The model factory supplies `ntypes` and
   `type_map`. Use the same element order for parameter rows, exclusions
   and statistics. Override `update_sel` only for descriptors that need
   neighbor counts or minimum distances from the dataset. Calibration
   uses `compute_input_stats` independently of neighbor selection.
1. Implement `call_graph` on the shared definition. It receives a
   `NeighborGraph` and the flat array of atom types. Accept the optional
   keywords `type_embedding` and `comm_dict`, both defaulting to `None`,
   and any declared physical conditions. The returned
   `GraphFeatures.invariant` has one row per node and `get_dim_out()`
   columns. A rotation matrix for the fitting network and Cartesian vector
   features have different consumers. Supply each only when the descriptor
   defines it. Call the component through its module interface so hooks run.
1. Express array operations using the input array namespace and device.
   Use NumPy to check individual equations. Construct learned layers such
   as `NativeLayer` directly from `dpmodel/nn/network.py`. Each PyTorch
   module owns its parameters, including weights with gradients disabled.
   Use `set_buffer` from `dpmodel/binding.py` for descriptor state such as
   DPA4C's feature means and standard deviations.
1. Bind the definition to its PyTorch class in `BaseDescriptor._implementations`
   in `execution/descriptors/__init__.py`. The PyTorch class in
   `execution/descriptors/dpa4c.py` inherits the shared equations and
   supplies tensor operations and mixed precision. Register the input
   name once on the shared definition.
1. Preserve the type, version, configuration, element order, networks and
   statistics in the source checkpoint. Reopen the file from a different
   directory and compare the task, learned parameters, persistent buffers
   and predictions. Keep explicit task sharing distinct from two layers
   initialized with equal weights.

### Specify which neighbors contribute

Use `dpmodel/neighbor/graph/` for periodic images, ownership and selection.
A cutoff in Å defines the candidate region. The descriptor determines which
candidates contribute.

- DPA4 and DPA4C use every eligible neighbor inside the cutoff. Check
  a crowded environment against the complete set of neighbors. For
  message passing, include an image whose force must return to its owner.
- [SE-A](../model/representations/se-e2-a.md) uses distance-ranked slots per element.
  Check the order of exclusions and truncation. Use the same slot order
  for statistics. An empty slot can contribute after normalization and a
  nonlinear embedding. Test both a vacancy and an excess of neighbors.

Override `supports_ranked_neighbors()` to return `True` for a fixed
ranked neighborhood, and `supports_full_neighbors()` to return `True`
when the descriptor can evaluate every neighbor inside the cutoff.
`BaseDescriptor` derives `requires_full_neighbors()` and
`uses_ranked_neighbors()` from those two capabilities and the active
selection in `uses_full_neighbors()`. Use `mixed_types()` to distinguish
a shared limit from per-species limits. For a selectable neighborhood,
follow `DescrptDPA1` in `dpmodel/descriptor/dpa1.py` and its base class
`SelectableDescriptor` in `dpmodel/descriptor/base_descriptor.py`, which
exposes `select_ranked_neighbors()`.

The explicit water input sets `fitting_net.vacuum_ref`. Without reference
energies, the isolated-atom correction stays disabled. To exercise this
calculation, use the
[reference energy example](../../examples/training/reference/input.json),
which also sets `model.preset_out_bias.energy`. For a full neighborhood,
verify this calculation before declaring `supports_graph_vacuum()`.

`BaseDescriptor.call` is optional and raises `NotImplementedError` by
default for graph-only descriptors. When implementing explicit
neighbor-slot evaluation for reference checks, `-1` marks a vacancy;
select the slots by hand for a small system and compare the result to
graph evaluation with identical weights and nonuniform statistics.
See `tests/python/models/descriptors/descriptor_cases.py` in the repository.

## Package an external component

This CPU example bounds the center atom's type features with `tanh`
before the DPA4C readout. The zero padding row remains zero. The pair
network still reads the original type table. This change preserves the
invariant feature width and uses the existing energy head and loss.

DPA4C can tabulate this transformation because each center feature
depends only on the atom type at a fixed charge and multiplicity. The
table builder calls the same method as the uncompressed calculation.
If your extension changes an equation that a compressed kernel cannot
represent, override `validate_compression()` to raise `NotImplementedError`
with the reason. Automatic freezing, explicit compression and compositions
all respect this check.

In an empty working directory, create `extension/pyproject.toml`.
Use an entry point in `deepmd.components.descriptor` for each accepted
descriptor name. The canonical name and its aliases must point to the same
declaration in the same distribution. The categories `model`, `descriptor`,
`fitting`, `long_range` and `interaction_kernel` have separate names.

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "bounded-center"
version = "0.1"
dependencies = ["deepmd-kit"]

[project.entry-points."deepmd.components.descriptor"]
bounded_center = "bounded_center:declaration"

[tool.setuptools]
py-modules = ["bounded_center"]
```

Save the following module as `extension/bounded_center.py`.
The declaration reuses the DPA4C field factory and supplies the class that
implements the transformation. The serialized type identifies the extension
on reload. A descriptor overriding `call` must also implement `call_graph`
so that graph evaluation uses the same equation.

```python
import torch

from deepmd.dpmodel import Component, lookup
from deepmd.execution.descriptors import DescrptDPA4C


class BoundedCenter(DescrptDPA4C):
    def build_center_type_features(
        self,
        type_embedding: torch.Tensor,
        atype: torch.Tensor,
        type_shift: torch.Tensor | None,
    ) -> torch.Tensor:
        centers = super().build_center_type_features(type_embedding, atype, type_shift)
        return torch.tanh(centers)

    def serialize(self) -> dict:
        return {**super().serialize(), "type": "bounded_center"}


declaration = Component(
    "descriptor",
    "bounded_center",
    BoundedCenter,
    lookup("descriptor", "dpa4c").fields,
)
```

To offer an alias, add it to the declaration's `aliases` tuple and give it
the same entry point target in `pyproject.toml`. DeePMD-kit saves the canonical
name. A name already used by a built-in component or a second distribution
in the same category causes a lookup error identifying both providers.

Install the extension from its parent directory in the environment with
DeePMD-kit installed. Extract a fresh example so the training outputs
have their own directory.

```bash
python -m pip install ./extension
dp skills example water &&
cd water &&
cp quickstart/dpa4c_explicit.json bounded.json
```

In `bounded.json`, change only `model.descriptor.type` from `dpa4c` to
`bounded_center`. Use the explicit input because it lists the arguments
needed to construct the descriptor. Keep the paths relative to `water/`
and run the following there. Each command starts a fresh process to
exercise plugin discovery.

```bash
export DEVICE=cpu
model=model.ckpt-2.pt
dp train bounded.json &&
dp show "$model" descriptor --json &&
dp test -m "$model" -s datasets/water/tiny &&
dp embed -m "$model" -s datasets/water/tiny -o features.hdf5
```

After two updates, `dp show` should report `bounded_center` and
`dp test` should report energy and force errors for both frames.
Inspect the [saved features](../inference/embedding.md) in
`features.hdf5`. This short run checks integration. It cannot establish
the accuracy of the potential.

Check the extension's equation independently. For this one-block
input the last eight descriptor components should equal the hyperbolic
tangent of the learned center embedding. From `water/`, select the
table rows by the original atom types and compare them with both frames.

```python
import h5py
import numpy as np
from deepmd import infer

with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    table = session.type_embeddings()["descriptor"]
    assert table.type_map == ("O", "H")
with h5py.File("features.hdf5") as data:
    group = data["tiny"]
    types = group["atom_types"][:]
    expected = np.tanh(table.values.numpy()[types])
    actual = group["descriptor"][:, :, -8:]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
```

The input has no padding and every center is defined. For other
descriptors, inspect each embedding's `type_map`, `virtual_rows` and
`padding_row` before indexing it.

## Verify the implementation

From the checkout root, run the DPA4C and plugin tests in a scratch
directory. The DPA4C test checks that both a feature loss and a force loss
reach every trainable parameter. It also compares the force loss gradient
of an attention weight with a centered finite difference. Check
`train.schema.json` for the built-in arguments. External components load
when selected, so generating the schema alone does not exercise discovery.

```bash
root="$PWD"
work=$(mktemp -d) &&
cd "$work" &&
dp doc-train-input --out-type json_schema > train.schema.json &&
suite="$root/tests/python/models/descriptors/dpa4c/test_training.py" &&
python -m pytest -q -rs \
    "${suite}::test_feature_and_force_losses_reach_the_parameters" \
    "$root/tests/python/models/test_plugin.py"
```

- **Forces and virials.** Compare a force component with the negative
  central difference of the total energy away from selection ties. For
  virials, strain the cell and coordinates together at fixed fractional
  positions. For force training, also perturb a parameter with a nonzero
  response and compare the derivative of the force loss.
- **State and deployment.** Compare the next update after restart to an
  uninterrupted step, including optimizer state and shared parameter
  identity. Freeze and reload each supported artifact and compare the
  requested outputs for the same configuration.
- **Device implementations.** Check which operator ran and compare values
  and required derivatives before timing. Match weights, graph, precision
  and requests. Separate compilation from steady execution and report
  variation across runs and peak memory.

### Test a compiler on a live model

Compare the same live module with direct and compiled execution.
This example needs a CPU compiler. Run from the checkout root with
`DEVICE=cpu`. It initializes the explicit water model without reading
a checkpoint. The three positions in Å form an isolated test geometry.

Request the same names in `outputs` and `parameter_gradients` so that
both the energy and the force terms of the test loss can reach model
parameters. The loss uses numerical values in eV and eV/Å to check the
two derivative paths. It is independent of any training labels.

```python
import json
from pathlib import Path

import torch

from deepmd import dpmodel, execution
from deepmd.structures import AtomicFrames

device = torch.device("cpu")
config = json.loads(Path("examples/quickstart/dpa4c_explicit.json").read_text())
model = dpmodel.build(config["model"]).to(device)
positions = torch.tensor(
    [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
    dtype=torch.float64,
    device=device,
)
frames = AtomicFrames(positions, torch.tensor([0, 1, 1], device=device))
target = execution.Target(device)
names = ("energy", "force")
request = execution.Request(outputs=names, parameter_gradients=names)
parameters = tuple(p for p in model.parameters() if p.requires_grad)


def evaluate_loss(compile_graph: bool) -> tuple[torch.Tensor, ...]:
    evaluate = execution.bind(model, request, target, compile=compile_graph)
    result = evaluate(frames)
    assert result.valid("force").all()
    loss = result["energy"].square().mean() + result["force"].square().mean()
    gradients = torch.autograd.grad(loss, parameters)
    return result["energy"], result["force"], *gradients


direct = evaluate_loss(False)
compiled = evaluate_loss(True)
torch.testing.assert_close(compiled, direct, rtol=1e-4, atol=1e-6)
```

The tolerances here apply to this single-precision example. Check
finite differences independently before using the direct calculation
as a reference. A force-only objective cannot identify an additive
constant in the energy. During training, parameter participation follows
the supervised quantities and contributing sites. A materialized zero
gradient alone cannot determine whether a parameter should be updated.

For a different compiler, check the selected callable and response
requirements in `execution/compilers.py`. Bind outside the step loop.
For deployment, `execution.build_entry` prepares the requested program.
Follow the [freeze guide](../freeze/freeze.md) to verify the published
file against the same source task.

### Verify tabulated embeddings

For descriptors that support [compression](../freeze/compress.md), compare
the embedding values and their first two derivatives before and after
tabulation. Test at knots and between them.

For each output component $y$ of the scalar embedding network, tabulation records a quintic polynomial on each interval $[x_l,x_{l+1})$. With $t=x-x_l$ and $h=x_{l+1}-x_l$, the polynomial is

```math
p_l(t) = y(x_l) + y'(x_l)t + \tfrac12 y''(x_l)t^2
       + a_3 t^3 + a_4 t^4 + a_5 t^5.
```

The remaining three coefficients solve $p_l(h)=y(x_{l+1})$, $p_l'(h)=y'(x_{l+1})$ and $p_l''(h)=y''(x_{l+1})$. Adjacent polynomials therefore match in value, slope and curvature. Between knots the interpolation is approximate.

A fused implementation can combine interpolation with the next matrix product. For [SE-A](../model/representations/se-e2-a.md), the product $\mathcal G^\mathsf{T}\mathcal R$ is a sum of outer products of the embedding and environment rows. Accumulating a row as soon as it is evaluated avoids storing the entire embedding matrix. The performance benefit depends on the actual inference program and hardware.

This explanation is adapted from Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
