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
- **PyTorch 2.13:** lowers generated CPU inference kernels single-threaded
  (`cpp.threads=1`, `cpp.dynamic_threads=False`,
  `cpp.max_horizontal_fusion_size=1`) while keeping SIMD enabled, to work
  around an upstream vectorized atomic-add codegen defect on scalar
  destination indices. Only external ATen/BLAS and neighbor-list calls still
  use multiple threads. On a 48-core AMD EPYC 7K62 CPU (median of 5 steps),
  a PyTorch 2.13 CPU `.pt2` matches or beats PyTorch 2.12 at 1 thread, but
  plateaus at ~1.1–1.3× scaling under multi-threading — measuring 2.37–3.60×
  slower at 8 threads and 2.96–4.68× slower at 16 threads across 375-atom
  DPA2 (graph and with-comm) and 648/1536-atom DPA4C compared with PyTorch
  2.12. For high-thread-count single-rank CPU `.pt2` deployment, freeze with
  PyTorch 2.12 (or use MPI domain decomposition with 1 thread per rank).

## Freeze a JAX model with Hessian output {{ jax_icon }}

Use `--hessian` to add coordinate-Hessian output to a frozen JAX energy model:

```bash
dp --jax freeze -c model.ckpt.jax -o model-hessian.hlo --hessian
```

The option applies to JAX `.hlo`, `.jax`, and `.savedmodel` outputs. A model
whose serialized definition already enables Hessian mode retains that mode even
when `--hessian` is omitted.
