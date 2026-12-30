# Choose numerical precision

Set {envvar}`DP_INTERFACE_PREC` before importing DeePMD-kit or starting `dp`.
This controls the default floating-point interface for coordinates and other inputs.
The total energy uses double precision in both modes.

| `DP_INTERFACE_PREC` | Interface | Total energy |
| ------------------- | --------- | ------------ |
| `high` (default)    | `float64` | `float64`    |
| `low`               | `float32` | `float64`    |

The descriptor and fitting network can specify their parameter precision independently.
Where supported, `"precision": "default"` follows the interface setting.
Check the [input reference](../../train/train-input.rst) and the chosen preset for explicit component defaults.

The {ref}`water quickstart <water-example>` combines the default double-precision interface with single-precision networks. The {download}`explicit DPA4C example <../../../examples/quickstart/dpa4c_explicit.json>` sets `precision` to `"float32"` in both `model.descriptor` and `model.fitting_net`.
Inspect the resolved definitions with [`dp show`](inspect.md).

[Mixed-precision training](../../train/training-advanced.md#mixed-precision) is off by default.
To enable it on a supported GPU, set `training.enable_amp` to `"bf16"` or `"fp16"`. DPA4 uses it in interaction blocks and spin-free DPA4C uses it for edge features. Native-spin DPA4C and Hessian supervision use full precision. Inference has separate precision settings.

Compare energy per atom, force components and virial on the same validation frames after a precision change.
Report the units and the maximum component error as well as the average.
Recheck the [frozen model](../../freeze/freeze.md) on the target device.
