# Complete held-out evaluation

Select the checkpoint on validation data. Use independent held-out systems to estimate errors for the selected checkpoint and the intended deployment artifact. Keep correlated frames from one trajectory together when splitting data.

## Check system coverage

Enumerate every held-out system and its `set.*` directories. For fixed-composition NumPy data, count the entries of `type.raw`. Expect three coordinate and force components per atom, one total energy per labeled frame and nine cell values per periodic frame. Check alignment and finite values for every evaluated label.

Decode `type.raw` through the ordered `type_map.raw` and map by element name. Without a dataset type map, verify the original index convention before comparison. A missing label contributes no sample to that metric.

## Evaluate all frames

Use a fresh detail prefix per system, artifact and head. This example evaluates a single-head checkpoint. Replace `selected` and `system_000` with identifiers for the actual evaluation.

```bash
mkdir -p details
mkdir details/selected || exit 1
dp test -m selected.pt -s held_out/system_000 -n 0 -d details/selected/system_000
```

For a multi-task checkpoint, inspect the branches and test one explicitly.

```bash
dp show selected.pt model-branch
mkdir -p details
mkdir details/selected_head || exit 1
dp test -m selected.pt -s held_out/system_000 -n 0 -d details/selected_head/system_000 --head SELECTED_BRANCH
```

The `-n 0` option selects all frames. For an exported single-head artifact omit `--head`. Avoid dotted prefixes such as `system.000` because the detail writer replaces the suffix. Preserve the command, exit status, log, model checksum and dataset identity.

## Check detail rows

For ordinary energy models, `.e.out` contains reference and predicted totals, `.e_peratom.out` contains the corresponding per-atom values and `.f.out` contains reference and predicted force components. Check that the energy files cover all frames and that the force file contains one row per atom slot per frame. For padded systems, exclude vacant slots and use each frame's real atom count. Use the per-atom energy columns directly or divide total errors by the real count exactly once.

Verify label availability against the source data before interpreting detail columns. Only count labeled frames and valid atoms. Check that every included prediction and reference is finite. Report unavailable metrics as `N/A`. Keep virial and stress conventions and units explicit.

## Report results

Report per-system MAE, RMSE, units, sample counts and the standard deviation of each reference quantity. For overall errors, accumulate the absolute and squared errors and their valid counts before dividing and taking the square root for RMSE. If producing parity plots, put the reference on the horizontal axis, prediction on the vertical axis and include an equal-scale identity line.

List any missing systems, labels, frames or failed commands. Compare the complete results with the declared accuracy requirements before recommending deployment.
