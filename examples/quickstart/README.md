# Train and check a water potential

Train a DPA4C Nano potential on the CPU for two updates. Compare a
whole-dataset evaluation with independent, one-frame Python calls. All
inputs are available offline. Both frames come from the training data.
Use independent structures to measure prediction accuracy before running
a simulation.

## Get the example

The commands below use a POSIX shell. For PowerShell, run
`dp skills read deepmd-install`. Start in a writable parent directory.
The copy command stops if `water` already exists, including a file or link
at that path.

```bash
dp skills example water &&
cd water
```

If you already have a copy, work from its `water/` directory. For a
source checkout, use a writable copy of `examples/`. In either case, keep
`quickstart/`, `datasets/` and `deployment/` directly under your working
directory. Training and evaluation resolve relative paths from there.

To find the offline guides, license and citation information, run

```bash
dp skills list
dp skills read deepmd-install references/credits.md
```

## Train the potential

Use a fresh copy so the checkpoints, curve and resolved input belong
to the same run. Keep the CPU setting for the following commands.

```bash
export DEVICE=cpu &&
dp train quickstart/dpa4c.json
```

The two periodic frames in `datasets/water/tiny/` are the first two from
`examples/datasets/water/train/0/set.000`, with coordinates wrapped into
the cell. Each contains 64 oxygen atoms (type 0) and 128 hydrogen atoms
(type 1). Positions and cell vectors are in Å, total energies in eV and
forces in eV/Å. There are no virial labels.

Check that `lcurve.out` has steps 1 and 2 with finite losses. Each step
uses one frame. The curve describes the batch before the update. The
files `model.ckpt-1.pt` and `model.ckpt-2.pt` contain the results after
the corresponding updates. Inspect the resolved input in `out.json`.

## Check the checkpoint

Check the element order, evaluate both frames with the second checkpoint
and compare all reported energies and forces with Python predictions.

```bash
dp show model.ckpt-2.pt type-map &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details &&
python quickstart/check_predictions.py
```

Expect O followed by H, two rows in `details.e.out` and 384 atom rows in
`details.f.out`. The [check script](./check_predictions.py) matches each
row to its source, frame and atom slot. It checks the labels against the
NPY files and the predictions against Python. The reported indices start
at zero, with the frame first.

Compare the script's root mean square errors (RMSE) with the `dp test`
summary. For energy per atom, the script divides each total energy
residual by 192 before taking the root mean square over two frames. For
force, it uses all 1,152 Cartesian components. A matching average alone
can hide an atom permutation or a sign error.

To inspect the first frame separately, run this Python code from the same
directory. Use `read_frame(1)` to inspect the second.

```python
from deepmd import infer
from quickstart.check_predictions import read_frame

with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    result = session.predict(read_frame(0), outputs=("energy", "force"))
    print(result["energy"][0], result["force"][0, 0])
    print(result["energy"].shape, result["force"].shape, result.valid("force").sum())
```

The first line gives total energy in eV and the force on the first
oxygen in eV/Å. The second gives shapes `(1,)` and `(1, 192, 3)` and
192 valid atoms. See `dp skills read deepmd-predict` for other outputs.

## Compare model inputs

For each alternative, start in a different empty parent directory and
repeat the copy, training and checkpoint checks. Change only the filename
after `dp train quickstart/`. Each run writes the same output names.

| Preset input  | Explicit input         | Model in the checkpoint                                         |
| ------------- | ---------------------- | --------------------------------------------------------------- |
| `dpa4c.json`  | `dpa4c_explicit.json`  | `standard` with a `dpa4c` descriptor and `ener` fitting network |
| `dpa4.5.json` | `dpa4.5_explicit.json` | `dpa4` with a `dpa4` descriptor and `dpa4_ener` fitting network |

Both presets select the `v20261111` Nano architecture with single-precision
weights. They supply no pretrained parameters. Each pair uses seeds 1, 2
and 3 for the descriptor, fitting network and sampling. Energy and force
weights are both 1. DPA4.5 uses a neutral singlet by default.

```bash
dp show model.ckpt-2.pt --json
```

Compare the resolved inputs in `out.json` within each pair. Then inspect
the effective settings saved in the checkpoints. The input requests
`fitting_net.vacuum_ref=true` but supplies no isolated-atom references,
so the checkpoint records `false`. Training also records H and O in
`info.observed_type`. The ordered `type_map` remains O, H.

Compare the losses by step and predictions by frame. The DPA4C
descriptor has 8 channels, a 6 Å cutoff and a fixed Gaussian basis.
DPA4.5 has 32 channels, `l_schedule=[1, 2]`, `mixing_layers=[2, 3]`,
`parity=true` and `kmax=0`.

## Analyze both frames

From the original DPA4C run, use a fresh directory for the analysis.

```bash
mkdir analysis &&
dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o analysis/embedding.hdf5 &&
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny \
    --frequency 10 --relative_v 1 -o analysis/spread.out
```

The HDF5 file stores descriptors, atomic features and their structure
sums. Check the frame order and atom types. The step numbers in
`spread.out` are 0 and 10. The relative virial deviation is dimensionless
with an offset of 1 eV per atom. Adjacent checkpoints illustrate the
calculation. Calibrate screening thresholds with independent models.

## Resume from step 1

Stay in the original DPA4C run directory. Follow **Replay a water
update** in the restart guide. It uses the same data paths and sends
all replay outputs to a fresh directory.

```bash
dp skills read deepmd-train references/restart.md
```

After the replay, compare step 2 of `lcurve.out` and `replay/lcurve.out`.
The two-step budget includes the completed step. To check the predictions
on both frames, write a fresh set of detail files.

```bash
DEVICE=cpu dp test -m replay/model.ckpt-2.pt -s datasets/water/tiny -d replay/details &&
cmp details.e.out replay/details.e.out &&
cmp details.f.out replay/details.f.out
```

For a deterministic CPU run both comparisons should be silent.

## Export and check both frames

This optional check requires a working CPU export toolchain. See
`dp skills read deepmd-freeze`. In the original DPA4C directory, use a
fresh output name if `model.pt2` already exists.

```bash
export DEVICE=cpu &&
dp freeze -c model.ckpt-2.pt -o model.pt2 &&
dp show model.pt2 deployment &&
python quickstart/check_predictions.py --deployed model.pt2
```

Each model supplies total energy, 576 force components and nine virial
components per frame. The script reports the largest direct difference
for each quantity, its location and the absolute tolerance. Virial
agreement checks export consistency. There are no measured virials in
this example. Keep the source checkpoint for further training.

## Check the same frame in LAMMPS

Read `dp skills read deepmd-lammps` to build and load the external plugin.
Use a program with the required device and external-neighbor entry.
Check `dp show model.pt2 deployment` first. A whole-frame CPU check alone
does not establish that LAMMPS can use the program.

With the matching program and plugin available, run a static evaluation
from `water/` with a fresh log and dump prefix.

```bash
lmp -var tag cpu -log cpu.log -in deployment/lammps/water/in.lammps &&
python -m deployment.lammps.water.check model.pt2 cpu
```

The checker compares IDs, types, positions, cell, total energy, forces and
the six pressure-derived virial components for frame 0. The input uses
`units metal`, zero velocities and `pair_coeff * * O H`. Six global
components cannot test all nine entries of an asymmetric atomic virial.

For the C and C++ examples, open `deployment/native/README.md`. For i-PI,
open `deployment/ipi/README.md`. See `dp skills read deepmd-simulation` for
other clients.
