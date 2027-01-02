# Compile training

Use a [compatible PyTorch build](/skills/deepmd-install/references/source.md#select-a-pytorch-build) and a C++ compiler. In a fresh copy of the [water example](training.md), edit `quickstart/dpa4c.json`. Set {ref}`training.enable_compile <training/enable_compile>` to `true` and run `dp train quickstart/dpa4c.json`. Check for the training compilation message and completion of both steps. Compare the errors with the uncompiled run on the same device. The first call includes compilation, so use a longer run to measure steady-state throughput.

Tasks that share only a type embedding compile independently.

To compile validation as well, set `validating.compiled_infer` to `true`. If `training.enable_compile` is `false`, validation runs eagerly. For repeated predictions outside training, [freeze the checkpoint](../freeze/freeze.md) as a `.pt2` package.

## CUDA training

With CUDA operators installed, make the allocated NVIDIA GPU visible. From a fresh example root, run the {download}`DPA4.5 water example <../../examples/quickstart/dpa4.5.json>`.

```bash
DEVICE=cuda DP_CUDA_TRAIN=1 dp train quickstart/dpa4.5.json
```

Check the device in the startup log and look for the second step in `lcurve.out`. {envvar}`DP_CUDA_TRAIN` enables optimized operators for supported models. It does not select the device or the numerical precision.

### Mixed precision

Automatic mixed precision (AMP) is off by default. Set {ref}`training.enable_amp <training/enable_amp>` to `"bf16"` or `"fp16"` on supported GPUs. On NVIDIA GPUs, BF16 requires compute capability 8.0 or higher and FP16 requires 7.0 or higher. A CPU run warns and ignores an explicit AMP request.

DPA4 applies AMP to interaction blocks. Spin-free DPA4C applies it to edge features. Native-spin DPA4C uses the model precision. [Hessian supervision](../model/outputs/hessian.md) disables AMP and TF32 for the derivative calculation. FP16 uses dynamic loss scaling. A rejected update consumes a batch without advancing the learning-rate schedule.

To use BF16 for the first 90% of the run, set `training.enable_amp` to `"bf16:0.9"`. The remaining steps disable both AMP and TF32, even if `training.enable_tf32` is enabled. The fraction applies to the total step count, including steps completed before restart.

For a full-precision comparison, omit `training.enable_amp` or set it to `null`, and disable `training.enable_tf32`. Compare predictions on the same validation frames with the same `validating.amp_infer` and `validating.tf32_infer` settings. Both default to `false`. The [inference environment variables](../env.md) do not affect training validation.
