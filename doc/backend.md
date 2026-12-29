# Backend

## Supported backends

DeePMD-kit supports seven backends: TensorFlow, TensorFlow 2,
PyTorch-TorchScript, PyTorch-Exportable, JAX, Paddle, and the NumPy-based DP
reference backend.
To use DeePMD-kit, you must install at least one backend.
Each backend does not support all features.
In the documentation, TensorFlow and TensorFlow 2 share
{{ tensorflow_icon }}, while PyTorch-TorchScript and PyTorch-Exportable share
{{ pytorch_icon }}. JAX {{ jax_icon }}, Paddle {{ paddle_icon }}, and DP
{{ dpmodel_icon }} use separate icons. Support notes spell out the exact backend
variant when the two implementations in a framework family differ.

### TensorFlow {{ tensorflow_icon }}

- Model filename extension: `.pb`
- Checkpoint filename extension: `.meta`, `.index`, `.data-00000-of-00001`

[TensorFlow](https://tensorflow.org) 2.8 is the first version to support Python 3.10.
DeePMD-kit does not use the TensorFlow v2 API but uses the TensorFlow v1 API (`tf.compat.v1`) in the graph mode.

### TensorFlow 2 {{ tensorflow_icon }}

- Model filename extension: `.savedmodeltf`
- Checkpoint directory extension: `.tf2`

The TensorFlow 2 backend uses the TensorFlow v2 eager API. Select it with
`dp --tf2` (alias `dp --tensorflow2`). It supports training, including
multi-task training and fine-tuning. Freezing, compression, and testing use a
`.savedmodeltf` export and therefore require graph-traceable model code.
Training stores checkpoints in a directory named after the `save_ckpt` prefix
with `.tf2` appended, such as `model.ckpt.tf2`.

For training, set
{ref}`training.enable_compile <training/enable_compile>` to `true` to enable
XLA compilation of the formatted lower-forward path. Setting
[`DP_JIT`](env.md#envvar-DP_JIT) enables the same model-level default and also
applies it to SavedModel export. Depending on the workload, compilation may
improve or reduce performance.

### PyTorch-TorchScript {{ pytorch_icon }}

- Model filename extensions: `.pth`, `.pt2` (DPA4/SeZM)
- Checkpoint filename extension: `.pt`

[PyTorch](https://pytorch.org/) 2.1 or above is required. Select this backend
with `dp --pt`. The `dp --pt freeze` command normally writes a TorchScript
`.pth` file. For a single-precision [DPA4/SeZM energy model](model/dpa4.md#freeze-to-pt2)
without spin, zone bridging or a denoising head, it automatically uses
PyTorch-Exportable to write a `.pt2` file.

### PyTorch-Exportable {{ pytorch_icon }}

- Model filename extensions: `.pte`, `.pt2`
- Checkpoint filename extension: `.pt`

Select this backend with `dp --pt-expt` (alias
`dp --pytorch-exportable`). It uses PyTorch with the backend-independent model
implementation and supports training, including multi-task training and
fine-tuning, freezing, change-bias, and testing. Compression support and export
requirements are documented on the corresponding descriptor pages. Training
can read LMDB datasets, and Python inference can use the optional vesin
neighbor-list implementation.

For recurring single-task FP32 DPA4C energy batches on NVIDIA CUDA, set
{ref}`training.enable_cuda_graph <training/enable_cuda_graph>` to `true`.
The default is `false`. Leave TF32, AMP and ZeRO off. Add
{ref}`training.enable_compile <training/enable_compile>` to trace energy,
force loss and parameter gradients together before Inductor compilation.
The sampler, neighbor builder, clipping, optimizer and checkpoints stay
outside capture. Other devices and unsupported configurations keep their
ordinary training path. Profiling disables replay. All model parameters,
including frozen layers, must be FP32 on CUDA. With DDP, replay without
compilation also requires an energy or atomic energy objective and no
contact clamp.

Each rank shares one memory pool and one set of inputs across up to 16
graphs. NCCL ranks agree on bucket sizes. A full cache runs new shapes
without padding or capture. Large batches also release cached graphs.
A new shape, including a single-frame tail, can require compilation.
Compare total and steady-state times for your workload. Restarting rebuilds
the cache. Copy training metrics before retaining them across replay steps.

Run `dp --pt-expt freeze` with a suffixless output name to select the
appropriate format automatically. Models that use a fixed-size neighbor list
default to `.pte`. Graph models default to an AOTInductor `.pt2` package.
Freeze a `.pt2` model on the device type you will use for inference, CPU or
CUDA.

[DPA4/SeZM](model/dpa4.md), DPA4.5 and [DPA4C](model/dpa4c.md) require
every neighbor within the cutoff. They use a graph automatically and reject
`--lower-kind nlist`. For other models, see [freezing a model](freeze/freeze.md)
for the available options.

### JAX {{ jax_icon }}

- DeepEval model filename extensions: `.jax`, `.hlo`, `.savedmodel`
- Checkpoint and lossless serialization extension: `.jax`

[JAX](https://jax.readthedocs.io/) 0.4.33 or above is required.
Both `.hlo` and `.jax` are customized format extensions defined in DeePMD-kit, since JAX has no convention for file extensions.
`.savedmodel` is the TensorFlow [SavedModel format](https://www.tensorflow.org/guide/saved_model) generated by [JAX2TF](https://www.tensorflow.org/guide/jax2tf), which needs the installation of TensorFlow.
Only the `.savedmodel` format supports C++ inference, which needs the TensorFlow C++ interface.
Export a `.savedmodel` for the device type you will use for inference.

Use `dp --jax train` to train a model. Both `dp test` and `DeepPot` can read
a `.jax` checkpoint directly. For a multi-task checkpoint, select a branch
with `--task` or the `head` argument in Python.

### Paddle {{ paddle_icon }}

- Model filename extensions: `.json` and `.pdiparams`
- Checkpoint filename extension: `.pd`

[Paddle](https://www.paddlepaddle.org.cn/) version 3.0 or above is required.

The `.pd` extension is used for model checkpoint storage, which is commonly utilized during training and testing in Python. The `.json` extension is for the model's computational graph in [PIR representation](https://www.paddlepaddle.org.cn/documentation/docs/zh/develop/guides/paddle_v3_features/paddle_ir_cn.html), while the `.pdiparams` extension stores model parameters. Both `.json` and `.pdiparams` files are exported together and used in model freezing and Python/C++ inference.

### DP {{ dpmodel_icon }}

> [!NOTE]
> This backend is only for development and should not take into production.

- Model filename extension: `.dp`, `.yaml`, `.yml`

DP is a reference backend for development, which uses pure [NumPy](https://numpy.org/) to implement models without using any heavy deep-learning frameworks.
Due to the limitation of NumPy, it doesn't support gradient calculation and thus cannot be used for training.
As a reference backend, it is not aimed at the best performance, but only the correct results.
The DP backend has two formats, both of which are backend-independent:
The `.dp` format uses [HDF5](https://docs.h5py.org/) to store model serialization data, which has good performance.
The `.yaml` or `.yml` use [YAML](https://yaml.org/) to save the data as plain texts, which is easy to read for human beings.
Only Python inference interface can load these formats.

NumPy 1.21 or above is required.

## Switch the backend

### Training

When training and freezing a model, use `dp --tf`, `dp --tf2`, `dp --pt`,
`dp --pt-expt`, `dp --jax`, or `dp --pd` in the command line to switch the
backend.

### Inference

When doing inference, DeePMD-kit detects the backend from the model filename.
For example, when the model filename ends with `.pb` (the ProtoBuf file), DeePMD-kit will consider it using the TensorFlow backend.
The same detection covers TensorFlow 2 `.savedmodeltf` models and
PyTorch-Exportable `.pte` and `.pt2` files, including DPA4/SeZM models frozen
with `dp --pt freeze`. For a `.pt` checkpoint, DeePMD-kit identifies the
PyTorch backend from the checkpoint contents.

## Convert model files between backends

If a model is supported by two backends, one can use [`dp convert-backend`](./cli.rst) to convert the model file between these two backends.

Conversion preserves the source model's neighbor selection. For example,
converting a TorchScript `.pth` model with a fixed-size neighbor list to
`.pt2` keeps the same limit. The filename extension alone does not tell
you whether a model uses a graph. Portable `.dp`, `.yaml` and `.yml`
files retain the source selection when specified. Choose a target backend
that supports that selection.

For per-atom virials with a fixed-size neighbor list, use
`dp convert-backend --atomic-virial model.pth model.pt2`. Graph exports
include per-atom virials automatically. Forces and total virials do not
require the option.
