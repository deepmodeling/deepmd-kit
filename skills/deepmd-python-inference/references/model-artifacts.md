# DeePMD model artifacts for inference

Read this reference when the model is a training checkpoint, its extension is
`.pt2`, or the correct backend/export path is unclear.

## Identify the artifact

A suffix identifies a serialization/backend route, not necessarily a model
family. In particular, both DPA3 and DPA4 training checkpoints use `.pt`. Never
classify a `.pt` checkpoint from its filename alone. Inspect its stored model
configuration when needed:

```bash
dp --pt show model.pt descriptor fitting-net type-map
```

| Artifact | Typical role                      | Inference guidance                                                                                                                                |
| -------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.pb`    | TensorFlow frozen model           | Load with `DeepPot` or use `dp test`.                                                                                                             |
| `.pth`   | Conventional PyTorch frozen model | Load with `DeepPot` or use `dp test`.                                                                                                             |
| `.pt`    | PyTorch training checkpoint       | Inspect before use. DPA4 supports eager Python evaluation and embedding extraction from a checkpoint; deployment normally uses a frozen artifact. |
| `.pt2`   | AOTInductor deployment archive    | Use supported inference paths in a compatible runtime; the suffix alone does not imply descriptor hooks, portability, or multi-rank support.      |

Backend selection for inference is normally determined from the model artifact.
Do not add a backend flag merely from the assumed model family.

## DPA4/SeZM

Evaluate a DPA4/SeZM checkpoint directly or [choose the export settings](dpa4-freeze-policy.md)
and freeze it for repeated inference. For a PyTorch Exportable checkpoint, run

```bash
dp --pt-expt freeze -c model.ckpt.pt -o frozen_model.pt2
```

For a single-precision PyTorch DPA4/SeZM energy checkpoint without spin or
zone bridging, run `dp --pt freeze` with the same arguments. For a multi-task
checkpoint, add `--head SELECTED_BRANCH` to export only the selected branch.
Evaluate the archive with:

```python
from deepmd.infer import DeepPot

model = DeepPot("frozen_model.pt2")
energy, force, virial = model.eval(coord, cell, atype)
```

For labeled data:

```bash
dp test -m frozen_model.pt2 -s /path/to/system -n 30
```

For a DPA4/SeZM energy model, `DeepPot.eval` returns energy, forces and
virial. Pass `atomic=True` to include per-atom energies and virials.
Use a DeePMD-kit and PyTorch installation compatible with the compiled
archive for both `DeepPot` and `dp test`.

Check that `atype` follows the model `type_map` and that coordinates/cells use
the units and shapes documented by `DeepPot`.

## Descriptors and DPA4 embeddings

For a DPA4 energy model without spin, use the training checkpoint or a
`.pt2` file from either freeze command with `dp eval-desc` or `dp embed`.
If an archive lacks the model weights, use the training checkpoint.

```bash
dp embed -m model.ckpt.pt -s /path/to/system -o embedding.hdf5
```

For a multi-task checkpoint, select the branch explicitly.

```bash
dp embed -m model.ckpt.pt -s /path/to/system -o embedding.hdf5 --head SELECTED_BRANCH
```

## Validation

- Confirm that the artifact exists and can be loaded in the target environment.
- Inspect the stored descriptor when `.pt` could mean DPA3 or DPA4.
- Confirm the type map before constructing `atype`.
- Run a small finite energy/force/virial evaluation before a large batch.
- Treat `.pt2` as a compiled deployment artifact, not a portable checkpoint.
  Export and validate it with a device and toolchain compatible with the final
  Python, C++, or LAMMPS runtime.

## References

- [DPA4 export, inference, and embeddings](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4.html)
- [Python inference](https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/python.html)
- [Show model information](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/show-model-info.html)
