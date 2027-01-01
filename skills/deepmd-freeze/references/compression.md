# Choose and validate compression tables

Compression replaces eligible functions with table lookups and interpolation.
It can increase file size. Whether it reduces evaluation time depends on the
model, device and operations that run. Keep the original weights and use
separate files for plain and compressed predictions.

## Start from the file you have

### DPA4C Nano water example

Work in `water/` with `datasets/water/tiny/`. Choose one input
below. For CPU export set `export DEVICE=cpu`. For an NVIDIA GPU, use
the device and precision settings in
`dp skills read deepmd-freeze references/gpu.md` before exporting.

- From a checkpoint, use `model.ckpt-2.pt` from the first training run in
  `dp skills read deepmd-train`. Freeze and compress in one pass.
  For a multi-task checkpoint add `--task NAME`.

  ```sh
  dp freeze -c model.ckpt-2.pt --compress -o compressed.pt2
  ```

- From an uncompressed export, use `model.pt2` from
  `dp skills read deepmd-freeze` or a matching `.pte`.
  The file must contain the portable weights. Rebuild it with explicit
  table spacing. Without an output suffix, `dp compress` keeps the
  input archive format. Specify `.pt2` for LAMMPS.

  ```sh
  dp compress -i model.pt2 -o compressed.pt2 --step 0.01
  ```

### Portable model

For your own model supporting NumPy tabulation, such as SE-A, run
`dp compress -i model.dp -o compressed.dp` beside the input file.
Portable input and output use `.dp`, `.yaml` or `.yml`. The default
output suffix for portable input is `.dp`. Generate DPA4C and SE-T
tables from a checkpoint or deployment archive.

## Check the descriptor

Run `dp show INPUT descriptor fitting-net --json`, replacing `INPUT` with
the file selected above. If the archive lacks the model definition,
consult the training input or original checkpoint. Keep its exclusions,
elements, precision and neighborhood. Export without compression if a
required feature conflicts with tabulation.

| Descriptor or neighborhood                            | Effect in an exported program                                                                                                                                                             |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DPA4C Nano                                            | Interpolates radial functions between zero and the cutoff. The default spacing is 0.01 Å. No training data or extrapolation region is needed.                                             |
| DPA4 or DPA4.5                                        | Export without `--compress`.                                                                                                                                                              |
| Full-neighborhood DPA-1 with `attn_layer` set to 0    | Looks up the type gates and interpolates the radial table on CPU or GPU. Forces and virials use the derivatives of this interpolation. Both `float32` and `float64` models are supported. |
| DPA-1 with attention, DPA-2 or a bounded neighborhood | Stores tables for conversion. The program evaluates the embedding network.                                                                                                                |

DPA-1 compression requires `tebd_input_mode` set to `strip` and
`resnet_dt` false. The `se_atten_v2` variant already uses stripped type
embeddings. With attention, only the type table is built. For DPA-2,
check these settings in `repinit`. Choose these settings before training.
Changing to `--lower-kind nlist` can change the physics even when all
neighbors fit, since empty slots can enter the attention normalization.

DPA4C compression requires a `float32` descriptor with empty
`descriptor.exclude_types`. Omit `degree_channels` for the standard
profile. Supported `channels` are 8, 16, 32, 64 and 128. Use 2, 3 or 4 for
`lmax` and 0, 2, 4 or 8 for `radial_modes`. Default CUDA builds cover
the preset shapes. For another supported shape, check for a build
with `DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`.

On CPU, omit `--compress` for multi-block DPA4C. Without charge
conditioning, the program evaluates the network even if the archive
stores tables. With charge conditioning, the export fails.

For charge-conditioned tables, set `default_chg_spin` in training.
To change states, use a `.pt2` that can rebuild its tables or keep
the uncompressed model. Check each target state separately. See
`dp skills read deepmd-python-inference references/model-artifacts.md`
for fixed tables, state selection and batching. For training settings,
see `dp skills read deepmd-model references/dpa4c.md`.

## Check the DPA4C CUDA requirements

For multiple blocks use `--lower-kind auto` and `.pt2`. The compact CUDA
path requires an eligible descriptor and no atom or pair exclusions.
Multiple blocks, zone bridging and native spin require a fused energy
network. Use a shared `fitting_net` with `float32` weights, at least one
hidden layer, a linear scalar output and `resnet_dt` false. Use
the same `tanh` or `silu` activation in all hidden layers and make each
hidden width divisible by four. Avoid width-doubling residuals,
including from the input to the first hidden layer. Omit prescribed
`atom_ener` values and leave `fitting_net.exclude_types` empty. Frame
or atomic parameters, active experts or a remaining case embedding
prevent fusion.

For a latent-charge long-range term, the compact path also requires LES
or SOG with at most 32 Gaussians, spline order at most 12 and no frame
or atomic parameters in `long_range.charge_net`.

- With one spin-free block and no bridge, the energy and charge
  networks can run separately from the descriptor. This requires
  the corresponding CUDA operators. The charge network can have up
  to eight channels. A separate energy network can use `float64`.
  It cannot require frame or atom parameters, an additional vacuum
  descriptor or active experts.
- With a bridge or multiple blocks, use one charge
  channel. The charge network must meet the same fused network
  requirements as `fitting_net`.

Keep `DP_AMP_INFER=0` and `DP_TF32_INFER=0`. Inspect `lower_input_kind`
and `canonical_has_long_range` with `dp show MODEL.pt2 deployment --json`,
then inspect device events as shown in
`dp skills read deepmd-freeze references/gpu.md`.
For the physical settings and MPI restrictions, see
`dp skills read deepmd-interactions references/long-range.md`. For spin
models see `dp skills read deepmd-interactions references/spin.md`.

## Set the range and spacing

For a radial embedding that uses the minimum neighbor distance, check the
log for the stored value. If missing, first freeze without `--compress`,
then supply the training input. For instance, with a DPA-1 model in
`plain.pte`, use the following command in the training directory.

```sh
dp compress -i plain.pte -o tabulated.pte -t input.json
```

Keep the training systems accessible at the paths in `input.json`.
For a selected task, supply a single-task input with that task's data
and type map. With a `.pte` or `.pt2` source, add
`--recompute-min-nbor-dist` to measure the minimum again.

For smooth edition embeddings, `--step` sets the base spacing in the
scalar network input. A smaller step increases memory and can reduce
interpolation error. The default is 0.01. Radial tables use this spacing
in the fine region and ten times this spacing in the coarse region.
Angular tables use ten and one hundred times the base spacing,
respectively. `--extrapolate` scales the outer bound (default 5).
Beyond the table, SE extrapolates along the endpoint tangent.
`--frequency` records a value in SE table metadata. It does not schedule
range checks. DPA4C ignores this option. These settings cannot establish
model accuracy at very short distances.

## Verify the compressed DPA4C water export

These checks use `compressed.pt2` from either water route above. For a
different model substitute its output file, evaluation data and task
conditions.

```sh
dp show compressed.pt2 deployment serialization-tree
dp test -m compressed.pt2 -s datasets/water/tiny -n 1
```

Look for the stored `compress` data. In `deployment`, a true
`auxiliary_tables` flag marks conversion-only tables. A missing or false
flag cannot confirm interpolation. Check both the predictions and the
operations that ran.

For NVIDIA GPUs follow the comparison and trace in
`dp skills read deepmd-freeze references/gpu.md` with your archive name.
For CPU water run the Python blocks under “Predict one frame in Python”
and “Export and check the first frame” in `quickstart/README.md` in one
session, replacing `model.pt2` with `compressed.pt2`. The exported force
and virial can be `float32` while total energy is `float64`. Continue in
the same session.

```python
from torch.profiler import ProfilerActivity, profile

print(exported[0].dtype, exported[1].dtype, exported[2].dtype)
with DeepPot("compressed.pt2", device="cpu") as model:
    print(model.metadata.get("auxiliary_tables", False))
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        model.eval(coord, cell, atype)
print([event.key for event in trace.key_averages() if "dpa4c" in event.key])
```

For this Nano example expect `deepmd::dpa4c_graph_compress` and
`deepmd::dpa4c_graph_compress_backward`. Other models can use different
interpolation paths. Repeat the numerical comparison against the plain
export on the same device. To include atomic energies and virials use
the five-output comparison in `dp skills read deepmd-freeze references/gpu.md`
with the matching device and filename. On CPU omit `torch.cuda.set_device(device)`.
Include dense environments and short contacts before timing a simulation.
