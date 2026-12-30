# Fit other properties

Use `property` to fit one or more invariant quantities per frame, such as the band gap or bulk modulus. The [DPA-1](../../examples/property/train/input_torch.json) and [DPA4](../../examples/property/train/input_dpa4.json) examples predict the HOMO energy, LUMO energy and band gap.

## Fitting network

Set `fitting_net.type` and `loss.type` to `"property"`. For a standard model,
choose the descriptor with `descriptor.type`. With a [DPA4 or DPA4.5](dpa4.md#presets)
or [DPA4C](dpa4c.md#presets) preset, specify `fitting_net` alongside `model.preset`.
Selecting `property` replaces the preset's energy fitting settings.

```json
{
  "fitting_net": {
    "type": "property",
    "intensive": true,
    "property_name": "band_prop",
    "task_dim": 3,
    "neuron": [
      240,
      240,
      240
    ],
    "resnet_dt": true,
    "seed": 1
  }
}
```

With `intensive: true`, the model averages the atomic contributions. With `false`, it sums them. Store the labels in `set.*/{property_name}.npy` with shape `(nframes, task_dim)`. For this example, `band_prop.npy` has three values per frame.

## Loss

Set `loss_func` to choose the objective and `metric` to choose the values reported in `lcurve.out`. Both accept `mae`, `smooth_mae`, `mse` and `rmse`.

```json
{
  "loss": {
    "type": "property",
    "metric": [
      "mae"
    ],
    "loss_func": "smooth_mae"
  }
}
```

## Prepare labels

This [dpdata](../data/dpdata.md) example adds three labels to a single structure from a `POSCAR` file. Replace the example row with the values for your configuration.

```py
import dpdata
import numpy as np
from dpdata.data_type import Axis, DataType

dpdata.System.register_data_type(
    DataType("band_prop", np.ndarray, shape=(Axis.NFRAMES, 3), required=False)
)
frame = dpdata.System("POSCAR", fmt="vasp/poscar")
frame.data["band_prop"] = np.array([[-0.236, 0.056, 0.292]], dtype=np.float32)
dpdata.MultiSystems(frame).to_deepmd_npy_mixed("property_data")
```

## Train and test the model

From the source directory, run the DPA-1 example.

```bash
cd examples/property/train
dp train input_torch.json
dp test -m model.ckpt.pt -s ../data/data_2 -d results -n 1
```

For the first frame, `results.property.out.0` contains one row per component, with the reference and prediction in separate columns.

## Data normalization

The property model scales each output by its standard deviation and adds its mean.

```math
p_{bias} (MLP(D_i))= MLP(D_i) * std+ mean
```

1. `std`: The standard deviation of the property label
1. `mean`: The average value of the property label

By default, `fitting_net.distinguish_types` is `true`: each element has its own output bias and scale. Set it to `false` to share output statistics across element types.
