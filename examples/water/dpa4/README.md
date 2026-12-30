# DPA4/SeZM water examples

This directory contains input files for training DPA4/SeZM on the
water example dataset. The recommended model and descriptor type is `DPA4`.
`dpa4`, `SeZM`, and `sezm` are accepted aliases for the same implementation.

Input files:

- `input_preset.json`: recommended new-training path using the
  `dpa4-nano-v20260911` preset.
- `input_dpa45.json`: the `dpa4.5-nano-v20261111` preset with ZBL zone bridging
  and the recommended optimizer setting. Train it with
  `dp train input_dpa45.json`.
- `input_dpa45_moe_multitask.json`: the `dpa4.5-nano-v20261111` preset with a
  mixture of experts (`moe`) in the descriptor and in the fitting network,
  shared by two tasks. Train it with
  `dp train input_dpa45_moe_multitask.json`, then merge the experts
  of one branch with
  `dp moe-merge model.ckpt.pt --task water_1 -o plain.pt`, or keep
  the weights of the elements with `--elements all`, and freeze the merged
  checkpoint as usual.
- `input.json`: advanced/manual architecture override example.
- `input-zbl.json`: energy training with ZBL zone bridging.
- `input_multitask.json`: multitask training with a shared descriptor and
  case-conditioned shared fitting network.
- `input_multitask_preset.json`: the same multitask training with the shared
  descriptor and fitting network taken from the named preset
  `dpa4-nano-v20260911`.
- `lmp/`: compact training configuration and LAMMPS smoke test.

From the repository root, train the manual configuration with

```bash
cd examples/water/dpa4
dp train input.json
dp test -m model.ckpt.pt -s ../data/data_3 -n 1
```

The bundled systems provide energies and forces. They have no virial
labels, so the training log shows `nan` for `mae_v` when that metric is
enabled.

`input_dens.json` records the direct-force denoising task for reference.
Training with the `dens` loss is unavailable.
