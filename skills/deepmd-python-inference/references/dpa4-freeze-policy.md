# DPA4 inference settings

Freeze a compiled DPA4 archive for the device type used in production. For CUDA export, `DP_TRITON_INFER` and `DP_CUDA_INFER` default to level 2 when unset. Select precision before export. This example disables TF32 and mixed precision for a molecular dynamics validation run.

```bash
export DP_TF32_INFER=0
export DP_AMP_INFER=0
dp freeze -c model.ckpt.pt -o model.pt2
dp test -m model.pt2 -s test_system -n 30
```

Set `DEVICE=cpu` during export to target a CPU on a host with GPUs. For a multi-task checkpoint, add `--head NAME` when freezing.

Record the checkpoint, head, device, runtime, command and active inference settings. If considering lower precision or other kernel settings, export a separate archive and compare predictions against the same checkpoint on representative inputs. Check stability with the intended dynamics and process count before production.
