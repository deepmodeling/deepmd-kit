# Compress a model and check the approximation

Compression replaces eligible functions with table lookups and interpolation.
It can increase file size. Measure evaluation time on the target device,
including the outputs your simulation needs.

## Start from a checkpoint

Run in `water/` after the CPU example in `dp skills read deepmd-train`.
Keep `model.ckpt-2.pt` and the original `details.e.out` and `details.f.out`.
Choose a fresh output filename. For a new task, use its own checkpoint
and data and choose the target device before freezing.

```sh
export DEVICE=cpu &&
dp freeze -c model.ckpt-2.pt --compress -o compressed.pt2 &&
dp show compressed.pt2 deployment --json &&
dp test -m compressed.pt2 -s datasets/water/tiny &&
python quickstart/check_predictions.py --deployed compressed.pt2
```

Compare both energies, all force components and both full virials.
The detail files refer to the original checkpoint. Agreement with the
unlabeled virials checks deployment consistency. For an accuracy test,
use independent labeled structures, including short contacts and
distances near the cutoff. Test any change to the periodic summation
method separately.

## Choose a compatible model

Inspect the checkpoint with `dp show model.pt descriptor fitting-net --json`.
Use the actual definition and weights for the task. For named tasks
add `--task NAME` to the inspection and freeze commands.

- DPA4C tabulates radial functions from zero to the cutoff. Choose a
  standard `float32` degree profile, no descriptor pair exclusions,
  `channels` in 8, 16, 32, 64 or 128, `lmax` in 2, 3 or 4 and
  `radial_modes` in 0, 2, 4 or 8. Check device support for the
  requested combination.
- DPA-1 uses `tebd_input_mode` set to `strip` with `resnet_dt` false.
  It precomputes the type gates. With `attn_layer` zero it can also
  interpolate the radial function.
- Use ordinary freezing for DPA4 and DPA4.5. For a composition, each
  selected embedding must support the features required by its
  consumers. Other terms retain their original calculations.

If no embedding can be tabulated, explicit compression fails. Check
the reported reason before retrying. Keep the trained neighborhood,
exclusions and physical conditions intact.

## Fix an electronic state

When a table depends on charge and spin multiplicity, use one state per
compressed program. A fixed source state must be preserved. Otherwise,
give `--charge-spin Q M` or use the common model default when appropriate.
For example, in a directory with a charge-conditioned `molecule.pt` and
a neutral singlet target, run

```sh
dp freeze -c molecule.pt --compress --charge-spin 0 1 -o singlet.pt2
```

Omitted inputs use the fixed state. Explicit values must match it on
every frame. To change states, use source weights with variable
conditions or freeze them without compression. See
`dp skills read deepmd-data references/molecules.md` for checks at
fixed geometry.

## Supply missing distance statistics

Some radial tables use the minimum training neighbor distance. If
the checkpoint lacks it, pass the training input for that task.
Start in the original training directory so the data paths still
refer to the same NPY or LMDB sources.

```sh
dp freeze -c model.pt --compress --training-script input.json -o tables.pt2
```

For a multi-task checkpoint use the corresponding named data in the
training JSON and add `--task NAME`. A stored minimum takes precedence.
DPA4C tables span the full radial interval and need no minimum.
For NVIDIA device checks, read
`dp skills read deepmd-freeze references/gpu.md`.
