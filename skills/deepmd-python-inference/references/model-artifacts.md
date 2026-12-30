# Choose a model artifact

Check how the file was produced. DeePMD-kit 4 reads `pt_expt` training checkpoints directly. The legacy PT implementation also used `.pt` for incompatible files. For deployment, freeze a compatible checkpoint on the target installation.

| File   | Use                                                                                                                               |
| ------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `.pt`  | Inspect and evaluate a training checkpoint. Restart requires optimizer state and training progress.                               |
| `.dp`  | Read a portable model for NumPy reference evaluation. Check which outputs the model can supply without automatic differentiation. |
| `.pte` | Evaluate an exported PyTorch program with a compatible Python installation.                                                       |
| `.pt2` | Run an AOTInductor package on a compatible target, including supported native applications.                                       |

## Inspect the definition

```bash
dp show model.pt descriptor fitting-net type-map --json
```

Read the `tasks` object by stored task name or `Default` for a single-task checkpoint. For a multi-task checkpoint, list the branches with `dp show model.pt model-branch` and add `--task NAME` to the JSON command to inspect a single head. Check the element order and required conditioning inputs. A frozen model can expose only the information saved with it.

## Freeze a checkpoint

For a single-head model, choose the output format explicitly. Without a suffix, automatic selection uses `.pt2` for a full neighborhood and `.pte` for a bounded neighborhood. Keep `--lower-kind auto` to preserve neighbor selection. The `nlist` option requests a bounded graph and can change DPA-1 and DPA-2 predictions.

```bash
dp freeze -c model.pt -o model.pt2
dp test -m model.pt2 -s system -n 30
```

Add `--task NAME` when freezing a multi-task checkpoint. Test the same head of the source checkpoint and compare the resulting single-head archive without a branch argument. Frozen energy models include per-atom virials for both neighborhoods.

Choose [DPA4 inference settings](dpa4-freeze-policy.md) before freezing that family. Check the target device, runtime libraries, PyTorch version and intended process count. Use the original checkpoint for feature extraction if a deployed program lacks the corresponding weights or methods.

## Validate the artifact

Evaluate the same small system from the checkpoint and the export. Compare the requested fields, frame and atom order, shapes, units and finite values. Confirm shape changes on a second system if deployment uses varying sizes. An archive that loads in Python still needs a check in its final native consumer.
