# Choose and validate compression tables

Compression replaces eligible functions with table lookups and interpolation.
It can increase file size. Whether it reduces evaluation time depends on the
model, device and operations that run. Keep the original weights and use
separate files for plain and compressed predictions.

## Start from the file you have

Run the following alternatives from the water example directory after the
DPA4C Nano restart. Select the deployment device before either command.
For CPU export run `export DEVICE=cpu`. For a specific NVIDIA GPU, follow
`dp skills read deepmd-freeze references/gpu.md`.

- From a checkpoint, freeze and compress in one pass. Add `--task NAME`
  for a multi-task checkpoint.

  ```sh
  dp freeze -c model.ckpt-2.pt --compress -o compressed.pt2
  ```

- From an uncompressed `.pt2` or `.pte` containing portable weights,
  rebuild a deployment file with explicit table spacing. Set the output
  suffix to `.pt2` for LAMMPS. A bare output prefix selects `.pte`.

  ```sh
  dp compress -i model.pt2 -o compressed.pt2 --step 0.01
  ```

- From a portable model supporting NumPy tabulation, such as SE-A, use
  `dp compress -i model.dp -o compressed.dp`. Portable input and output
  use `.dp`, `.yaml` or `.yml`. Generate DPA4C and SE-T tables from a
  checkpoint or deployment archive.

## Check the descriptor

Use `dp show model.ckpt-2.pt descriptor fitting-net --json` to inspect the
trained configuration. Keep its exclusions, elements, precision and
neighborhood. Export without compression if a required feature conflicts
with tabulation.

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

DPA4C compression requires a `float32` descriptor, standard degree
channels and empty `descriptor.exclude_types`. Supported `channels` are
8, 16, 32, 64 and 128, `lmax` is 2, 3 or 4 and `radial_modes` is 0, 2,
4 or 8. Default CUDA builds cover the preset shapes. For a different
supported shape, check for a build with `DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`.

For multiple DPA4C blocks on NVIDIA GPUs, use automatic layout selection
and `.pt2`. The fused energy network requires shared `float32` layers
with `tanh` or `silu`, hidden widths divisible by four, no width-doubling
residuals and `resnet_dt` false. Atom and pair exclusions, frame and atom
parameters or a remaining case embedding can prevent this route.
For charge-conditioned tables, set `default_chg_spin` in training and
check each target state separately. On CPU, keep a charge-conditioned
multi-block model uncompressed. For the state format read
`dp skills read deepmd-model references/dpa4c.md`. For long-range or
spin models also read `dp skills read deepmd-interactions`.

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
These settings cannot establish model accuracy at very short distances.

## Verify the exported file

```sh
dp show compressed.pt2 serialization-tree
dp test -m compressed.pt2 -s datasets/water/tiny -n 1
```

Look for the stored `compress` data. If the export log says the program
evaluates the embedding network, the tables only accompany the weights.
For a frozen energy model, inspect the program directly in Python.

```python
from deepmd.infer import DeepPot

with DeepPot("compressed.pt2") as model:
    meta = model.metadata
    print("bounded neighbors", meta["bounded_neighbors"])
    print("tables for conversion only", meta.get("auxiliary_tables", False))
    print("graph edge precision", meta["graph_edge_dtype"])
```

Use the conversion flag together with the presence of tables. An
uncompressed model can also report `False`. For DPA4C Nano, compare
`compressed.pt2` to the checkpoint using the same first frame as in
`dp skills read deepmd-freeze`. Also compare against the plain export on
the same device. Inspect maximum component errors and array dtypes.
For the compressed CPU water model, force and virial can be `float32`
while total energy is `float64`. Use `atomic=True` in both calls to
`DeepPot.eval` when checking atomic energies and virials. Include dense
environments and short contacts before timing a simulation.
