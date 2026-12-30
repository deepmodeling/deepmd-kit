# Train a model

Run the water example from its input directory so that the relative dataset paths resolve.

```bash
cd "$deepmd_source_dir/examples/water/se_e2_a"
dp train input.json
```

To start the same run from Python, call `train` in the input directory.

```python
from deepmd.train.commands import train

train("input.json")
```

This example uses three training systems and one validation system. To train on your own data, set {ref}`training_data.systems <training/training_data/systems>` and {ref}`validation_data.systems <training/validation_data/systems>` to your [system paths](../data/system.md). Both accept [LMDB datasets](../data/system.md#lmdb-datasets).

## Read the learning curve

At each {ref}`disp_freq <training/disp_freq>` interval, check {ref}`disp_file <training/disp_file>` (default `lcurve.out`) for training (`_trn`) and validation (`_val`) errors and the learning rate (`lr`). The columns depend on the loss and labels. In this example, `rmse_e` measures the root mean square error in energy per atom and `rmse_f` measures the error in force components. Set {ref}`numb_btch <training/validation_data/numb_btch>` to choose how many validation batches to sample.

To plot the errors, run the following script in the training directory.

```py
import numpy as np
import matplotlib.pyplot as plt

data = np.genfromtxt("lcurve.out", names=True)
for name in data.dtype.names[1:-1]:
    plt.plot(data["step"], data[name], label=name)
plt.legend()
plt.xlabel("Step")
plt.ylabel("Loss")
plt.xscale("symlog")
plt.yscale("log")
plt.grid()
plt.show()
```

## Save a checkpoint

The trainer writes a checkpoint every {ref}`save_freq <training/save_freq>` steps. With the default {ref}`save_ckpt <training/save_ckpt>` prefix, `model.ckpt.pt` points to the latest checkpoint. Use it to [resume training](training-advanced.md#resume-training) or [freeze the model](../freeze/freeze.md).

> [!WARNING]
> The water data in `examples/water/data` are intended for testing. They are too limited to train a production model.
