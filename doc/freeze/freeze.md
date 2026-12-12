# Freeze a model

The trained neural network is extracted from a checkpoint and dumped into a model file. This process is called "freezing" a model.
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
dp --pt freeze -o model.pth
```

in the folder where the model is trained. The output model is called `model.pth`.

In [multi-task mode](../train/multi-task-training), you need to choose one available heads (e.g. `CHOSEN_BRANCH`) by `--task` (aliases: `--head`, `--model-branch`)
to specify which model branch you want to freeze:

```bash
dp --pt freeze -o model_branch1.pth --task CHOSEN_BRANCH
```

The output model is called `model_branch1.pth`, which is the specifically frozen model with the `CHOSEN_BRANCH` head.
:::

:::{tab-item} PyTorch-Exportable {{ pytorch_icon }}

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model
```

The backend writes `.pte` for the dense neighbor-list lower form and `.pt2` for
the graph lower form. A suffixless output lets DeePMD-kit select the matching
extension. `--lower-kind graph` requires a graph-eligible model. Conversely, a
graph-capable DPA model may override a requested `nlist` lower with the graph
form and emit a warning. In multi-task mode, select a model branch with
`--task CHOSEN_BRANCH` (aliases: `--head`, `--model-branch`).

By default, freezing a graph model also exports its communication artifact when applicable. For a single-rank deployment, you can omit it with `--single-rank` (equivalently, `--no-comm-artifact`):

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model.pt2 --single-rank
```

Models that require this artifact for multi-rank inference must be frozen with the default settings before deployment on multiple ranks.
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
serialization, or a JAX2TF `.savedmodel` model. The `.hlo` and `.savedmodel`
formats work with the normal `dp test`/`DeepPot` route; `.jax` is intended for
checkpoint round-tripping and JAX-MD and is not a DeepEval model format. The
`.savedmodel` format requires TensorFlow and is the JAX format that supports the
C++ inference interface.
:::

::::

## CPU `.pt2` threading policy {{ pytorch_icon }}

AOTInductor bakes its CPU threading policy into the generated kernels at freeze
time (training and CUDA `.pt2` artifacts are unaffected):

- **PyTorch 2.12 and 2.14+:** generated CPU inference kernels force dynamic
  multi-threaded loops (`cpp.min_chunk_size=1`, `cpp.dynamic_threads=True`),
  scaling across the runtime thread count.
- **PyTorch 2.11:** keeps PyTorch's default loop threshold and thread policy
  and disables CPU SIMD (`cpp.simdlen=1`).
- **PyTorch 2.13:** lowers generated CPU inference kernels single-threaded and
  scalar (`cpp.threads=1`, `cpp.dynamic_threads=False`, `cpp.simdlen=1`), to
  work around upstream CPU Inductor codegen defects (vectorized parallel
  atomic-add on scalar destination indices, and `CppVecKernel` reusing a
  scatter's `vec_to_array` index temporary before its declaration in a fused
  gather). Only external ATen/BLAS and neighbor-list calls still use multiple
  threads and SIMD. For high-throughput single-rank CPU `.pt2` deployment,
  freeze with PyTorch 2.12 (or PyTorch 2.14+ once supported), or use MPI domain
  decomposition with 1 thread per rank.

## Freeze a JAX model with Hessian output {{ jax_icon }}

Use `--hessian` to add coordinate-Hessian output to a frozen JAX energy model:

```bash
dp --jax freeze -c model.ckpt.jax -o model-hessian.hlo --hessian
```

The option applies to JAX `.hlo`, `.jax`, and `.savedmodel` outputs. A model
whose serialized definition already enables Hessian mode retains that mode even
when `--hessian` is omitted.
