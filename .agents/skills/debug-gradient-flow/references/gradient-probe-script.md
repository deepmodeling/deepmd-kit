# A directional derivative through a force

Save this example as `probe.py` in a scratch directory. Run it on CPU with double precision.

```bash
DEVICE=cpu DP_INTERFACE_PREC=high python probe.py
```

The two atoms lie inside the cutoff. A fixed synthetic force target of 0.5 eV/Å on the first atom gives a scalar objective. This checks one trainable descriptor tensor without involving data loading, loss normalization or an optimizer.

```python
import torch
from deepmd.pt_expt.model.get_model import get_model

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
for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        grad = parameter.grad
        print(name, None if grad is None else grad.norm().item())

name, weight = next(
    (name, p) for name, p in model.named_parameters() if "descriptor" in name
)
assert weight.grad is not None and torch.isfinite(weight.grad).all()
direction = weight.grad.sign()
expected = (weight.grad * direction).sum()
assert expected > 0
base = weight.detach().clone()
try:
    for h in (1e-4, 1e-5, 1e-6):
        losses = []
        for step in (h, -h):
            with torch.no_grad():
                weight.copy_(base + step * direction)
            losses.append(force_loss().detach())
        estimate = (losses[0] - losses[1]) / (2 * h)
        print(name, h, expected.item(), estimate.item())
finally:
    with torch.no_grad():
        weight.copy_(base)
```

The last three lines show the parameter, perturbation size, gradient projection and central difference. For a fixed direction `d` and loss `L`, compare the inner product of the gradient and `d` with `(L(w + h*d) - L(w - h*d)) / (2*h)`. The two estimates should agree over a range of step sizes before rounding dominates. Keep the force computation differentiable during both perturbed evaluations. Only the parameter copies use `no_grad`.

The direction here tests the overall response of one tensor. To investigate a missing component, choose the suspect parameter and a direction independent of its computed gradient, such as a unit vector along that component. If the numerical derivative is also zero, check the geometry and physical symmetry before drawing a conclusion. Compare eager and compiled paths on the real training batch separately.
