# DPA4 freeze-time inference policy

Freeze a DPA4 `.pt2` archive on the device type you will use for inference.
CUDA exports default to `DP_TRITON_INFER=2` and `DP_CUDA_INFER=2` for both
PyTorch backends. Set the precision options before export. For molecular
dynamics with a PyTorch Exportable checkpoint, use

```bash
export DP_TRITON_INFER=2
export DP_CUDA_INFER=2
export DP_TF32_INFER=0
export DP_AMP_INFER=0
dp --pt-expt freeze -c model.ckpt.pt -o frozen_model.pt2
```

For a single-precision PyTorch DPA4/SeZM energy checkpoint without spin or
zone bridging, use `dp --pt freeze` with the same arguments. To target a CPU
on a host with GPUs, set `DEVICE=cpu` during export.

Validate accuracy and stability before using Triton level 3, TF32 or AMP in
production. Record all four settings, device and runtime, input and output
hashes, freeze command, log and exit code with the archive.
