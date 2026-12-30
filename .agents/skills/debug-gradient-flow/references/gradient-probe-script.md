# A directional derivative through a force

Save this example as `probe.py` in a scratch directory. Run it on CPU with double precision.

```bash
DEVICE=cpu DP_INTERFACE_PREC=high python probe.py
```

The two atoms lie inside the cutoff. A fixed synthetic force target of 0.5 eV/Å on the first atom gives a scalar objective. This checks the first weight in the radial embedding network without involving data loading, loss normalization or an optimizer.

```python
import torch
from deepmd.model import get_model

model = get_model(
    {
        "type_map": ["H"],
        "descriptor": {
            "type": "se_e2_r",
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "sel": [3],
            "neuron": [8, 8],
            "precision": "float64",
            "seed": 19,
        },
        "fitting_net": {"neuron": [8], "precision": "float64", "seed": 29},
    }
).train()
xyz = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.3, 0.0]]], dtype=torch.float64)
types = torch.zeros((1, 2), dtype=torch.int64)


def force_loss() -> torch.Tensor:
    pred = model(xyz.clone().requires_grad_(), types, None)
    return (pred["force"][0, 0, 0] - 0.5).square()


force_loss().backward()
weight = model.get_descriptor().embeddings[(0,)].layers[0].w
assert weight.grad is not None and torch.isfinite(weight.grad).all()
direction = torch.zeros_like(weight)
direction[0, 0] = 1.0
expected = (weight.grad * direction).sum()
assert expected != 0
base = weight.detach().clone()
try:
    for h in (1e-4, 1e-5, 1e-6):
        losses = []
        for step in (h, -h):
            with torch.no_grad():
                weight.copy_(base + step * direction)
            losses.append(force_loss().detach())
        estimate = (losses[0] - losses[1]) / (2 * h)
        print(h, expected.item(), estimate.item())
        torch.testing.assert_close(estimate, expected, rtol=1e-6, atol=1e-10)
finally:
    with torch.no_grad():
        weight.copy_(base)
```

Each line shows the perturbation size, gradient projection and central difference. For a fixed direction `d` and loss `L`, compare the inner product of the gradient and `d` with `(L(w + h*d) - L(w - h*d)) / (2*h)`. The two estimates should agree over a range of step sizes before rounding dominates. Keep the force calculation differentiable during both perturbed evaluations. Only the parameter copies use `no_grad`.

The unit direction selects a single weight independently of its computed gradient. Choosing a direction from the gradient itself can omit a component that was incorrectly set to zero. To investigate another parameter, choose a component with a known response. If the numerical derivative also vanishes, check the geometry and physical symmetry. Repeat the comparison on the real training batch and execution path.
