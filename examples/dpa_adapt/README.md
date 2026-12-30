# Predicting the QM9 HOMO-LUMO gap with ADAPT

Use a pretrained DPA checkpoint (`.pt`) whose type map includes H, C, N, O
and F. The bundled data has five training molecules and three test molecules.
Each system stores the gap in `set.000/gap.npy` in eV.

## Run the example

Run either script from this directory, replacing `model.pt` with your
checkpoint path. For a multitask checkpoint, append `--head` followed by
the branch name. The head-training script saves checkpoints to
`dpa_output/` and reuses a completed run. Use a fresh working directory
when changing the checkpoint or branch.

```sh
python scripts/run_evaluate_frozen_sklearn.py model.pt
python scripts/run_evaluate_frozen_head.py model.pt
```

The first script fits a Ridge regressor to the frozen descriptors. The
second trains a property head for five steps with the descriptor fixed.
Both report MAE, RMSE and R² on the test set. This small split demonstrates
the workflow and is too small for an accuracy benchmark.

## Regenerating the data

`scripts/prepare_data.py` is provided only for reproducibility. It rebuilds the
included `data/` directory from raw GDB9/QM9 files.

Run it only if you want to recreate the processed data:

```bash
python scripts/prepare_data.py
```

The script downloads `gdb9.tar.gz`, extracts the raw SDF and CSV files into
`raw/`, converts the first 8 molecules to `deepmd/npy`, and writes HOMO-LUMO gap
labels as `gap.npy`.
