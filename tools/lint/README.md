# Array construction checks

Run the Pylint hook from the repository root to check both packages in `src/python/` and the kernel tools in `tools/kernels/`.

```sh
prek run pylint --all-files
```

The hook checks direct calls through `torch`, `xp` and `np` to the constructors listed in [`DPChecker.visit_call`](deepmd_checker.py). For calls such as `torch.zeros`, `xp.ones` and `np.empty`, specify the intended precision and placement. Use the input array as the reference when the result should share its dtype and device.

- `E8001` requires a `device` keyword for PyTorch (`torch`) and Array API (`xp`) constructors.
- `E8002` requires a `dtype` keyword for those constructors and NumPy (`np`).
