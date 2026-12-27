# Freeze a model

The trained neural network is extracted from a checkpoint and dumped into a model file. This process is called "freezing" a model.
When freezing with PyTorch or PyTorch-Exportable, the log includes BibTeX entries for DeePMD-kit and the methods used by the selected model. LAMMPS reports the available references when it loads the frozen model. Use `-nocite` to suppress LAMMPS citations.

To freeze a model, typically one does

::::{tab-set}

:::{tab-item} TensorFlow {{ tensorflow_icon }}

```bash
dp freeze -o model.pb
```

in the folder where the model is trained. The output model is called `model.pb`.
The idea and part of our code are from [Morgan](https://blog.metaflow.fr/tensorflow-how-to-freeze-a-model-and-serve-it-with-a-python-api-d4f3596b3adc).
:::

:::{tab-item} TensorFlow 2 {{ tensorflow_icon }}

```bash
dp --tf2 freeze -c model.ckpt -o model.savedmodeltf
```

When `-c` names a checkpoint prefix, the backend also checks the corresponding
path with `.tf2` appended, so the example reads `model.ckpt.tf2` and writes the
TensorFlow SavedModel to `model.savedmodeltf`. If `-c` is omitted, it defaults
to the current directory. For a multi-task checkpoint, select a branch with
`--task CHOSEN_BRANCH` (aliases: `--head`, `--model-branch`). SavedModel export requires graph-traceable model code;
descriptor-specific export requirements are documented on the corresponding
model pages.
:::

:::{tab-item} PyTorch-TorchScript {{ pytorch_icon }}

```bash
dp --pt freeze -o model
```

Run the command in the training directory. It normally writes a TorchScript
file named `model.pth`. For a single-precision [DPA4/SeZM energy model](../model/dpa4.md#freeze-to-pt2)
without spin, zone bridging or a denoising head, it automatically uses
PyTorch-Exportable to write `model.pt2`.

In [multi-task mode](../train/multi-task-training.md), use `--task` (aliases
`--head` and `--model-branch`) to select the branch to freeze.

```bash
dp --pt freeze -o model_branch1 --task CHOSEN_BRANCH
```
:::

:::{tab-item} PyTorch-Exportable {{ pytorch_icon }}

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model
```

On both CPU and CUDA, the default `--lower-kind auto` uses a graph when
the model supports it. With `-o model`, a graph gives `model.pt2` and a
fixed-size neighbor list gives `model.pte`. In multi-task mode, select a branch
with `--task CHOSEN_BRANCH` (aliases `--head` and `--model-branch`).

Use `--lower-kind graph` to require all neighbors within the cutoff.
[DPA-1](../model/train-se-atten.md) and [DPA-2](../model/dpa2.md) also
accept `--lower-kind nlist` to limit the neighbor count.
DPA4/SeZM, DPA4.5 and DPA4C require a graph. Native-spin models use a
graph and virtual-atom spin models require a fixed-size list.

For C++ or LAMMPS, specify `.pt2` and freeze on the device type used for
inference. Set `DEVICE=cpu` to target the CPU on a machine with GPUs.

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model.pt2
```

For single-rank inference, `--single-rank` (alias `--no-comm-artifact`)
omits the separate MPI communication program when the model uses one.
Leave this option off for multi-rank runs.
:::

:::{tab-item} Paddle {{ paddle_icon }}

```bash
dp --pd freeze -o model
```

in the folder where the model is trained. The output model is called `model.json` and `model.pdiparams`.

In [multi-task mode](../train/multi-task-training.md), you need to choose one available heads (e.g. `CHOSEN_BRANCH`) by `--task` (aliases: `--head`, `--model-branch`)
to specify which model branch you want to freeze:

```bash
dp --pd freeze -o model_branch1 --task CHOSEN_BRANCH
```

The output model is called `model_branch1.json`, which is the specifically frozen model with the `CHOSEN_BRANCH` head.
:::

:::{tab-item} JAX {{ jax_icon }}

```bash
dp --jax freeze -c model.ckpt.jax -o model.hlo
```

The JAX backend can write a StableHLO `.hlo` model, a lossless `.jax`
serialization, or a JAX2TF `.savedmodel` model. You can use all three
formats with `dp test` or `DeepPot`. For C++ inference, use `.savedmodel`,
which requires TensorFlow and a model compatible with JAX2TF.
:::

::::

## Freeze a JAX model with Hessian output {{ jax_icon }}

Use `--hessian` to add coordinate-Hessian output to a frozen JAX energy model:

```bash
dp --jax freeze -c model.ckpt.jax -o model-hessian.hlo --hessian
```

The option applies to JAX `.hlo`, `.jax`, and `.savedmodel` outputs. A model
whose serialized definition already enables Hessian mode retains that mode even
when `--hessian` is omitted.
