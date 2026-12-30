# Floating-point precision of the model

Set {envvar}`DP_INTERFACE_PREC` before importing DeePMD-kit or running `dp`. The default, `high`, selects `float64` for the model interface. Use `low` for `float32`. Total energy uses `float64` in both cases.

The descriptor and [fitting network](train-energy.md#the-fitting-network) can each specify their parameter precision. For components that accept `"precision": "default"`, this value follows the interface precision. Check the selected model or preset for its defaults. For example, the DPA4 descriptor defaults to `float32`.

To use single-precision networks with a double-precision interface, keep `DP_INTERFACE_PREC=high` and set `precision` to `"float32"` in both components. Check errors on the same validation frames after changing precision. See [mixed-precision training](../train/training-advanced.md#mixed-precision) and [inference settings](dpa4.md#inference-precision-and-performance) for controls that affect individual operations.
