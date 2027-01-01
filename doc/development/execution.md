# Execute a model

The requested outputs and any further differentiation determine which
model features and response terms must remain available. Bind this
calculation outside the step loop. Start from
`execution/binding/evaluator.py` for a live model and
`execution/binding/entry.py` for deployment. Check each requested derivative
before replacing any part with a device kernel.

## Exchange features across partitions

A descriptor that needs remote features can receive an exchange object
through `comm_dict`. Pass it to `exchange_graph_rows(rows, comm_dict)`
when present, keeping graph node order. A local evaluation can omit it.
Check both a split configuration and an empty partition. Compare values
and gradients by atom identity against the unsplit calculation.

## Test a compiler on a live model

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
from deepmd.atomistic.frames import AtomicFrames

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

The training compiler in `execution/compile/capture.py` receives a graph, device, training mode
and optional direction argument. Check the forward and the required
backward graphs with the same parameters. For deployment, `execution/compile/aoti.py`
receives the tensor function, representative inputs, dynamic shape
constraints and the selected evaluator. Preserve external calls and
report operator dependencies. Check the exported entry on independent
frames against the supplied reference outputs.
Follow the [freeze guide](../freeze/freeze.md) to verify the published
file against the same source task.

## Verify tabulated embeddings

For descriptors that support [compression](/skills/deepmd-freeze/references/compression.md), compare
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
