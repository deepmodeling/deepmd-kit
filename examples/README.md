# Choose a DeePMD-kit example

Start with [periodic water](quickstart/README.md). Train DPA4C Nano for
two CPU updates and check both frames against Python predictions.
You can also resume from the first checkpoint, freeze the model and
compare frame 0 with LAMMPS. The example includes `v20261111` Nano
presets and explicit inputs for DPA4C and DPA4.5.

## Run from the example root

With DeePMD-kit installed, start in a writable directory without a
`water/` subdirectory to get the offline example.

```sh
dp skills example water &&
cd water
```

Continue with [training](quickstart/README.md#train-the-potential)
in `quickstart/README.md` inside `water/`.

The offline copy contains only the water quickstart and its client files.
The C and C++ examples need the native SDK. LAMMPS needs the external
plugin and, for the source NiO example, the SPIN package. The i-PI
example requires both the server and `dp_ipi`. Install the `dpa-adapt`
extra for the molecular gap example.

For the full collection, use a writable copy of `examples/` from the source
checkout. Run the commands from its root, where `datasets/` and `training/`
are siblings. Start independent runs in fresh copies to keep their results
separate. These short runs check the workflow. Use larger datasets and
independent validation to assess predictive accuracy.

## Reuse the water data

The type order is O, H. The two frames in `datasets/water/tiny` also
appear in `datasets/water/train/0`. Both [LMDB databases](training/lmdb/README.md)
draw from the NumPy training systems. Use `datasets/water/validation` as
a separate evaluation set when training on all of `datasets/water/train`.
Point to these subdirectories explicitly. The parent `datasets/water/`
also contains the [tensor systems](properties/tensors/README.md).

## Prepare data and train

| Goal                                                                                       | Example                                               |
| ------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| Convert VASP output to NPY and check the saved frame                                       | [Data conversion](vasp_to_npy/README.md)              |
| Train and validate DPA4.5 with separate LMDB databases                                     | [Water in LMDB](training/lmdb/README.md)              |
| Batch isolated molecules of different sizes                                                | [Nonperiodic systems](training/nonperiodic/README.md) |
| Supply a temperature per frame or per atom                                                 | [Additional inputs](training/parameters/README.md)    |
| Share a descriptor and fitting network across tasks                                        | [Two water tasks](training/multitask/README.md)       |
| Choose a short-range bridge, reference energies, expert routing or long-range interactions | [Water models](training/water/README.md)              |
| Fit second derivatives of the energy                                                       | [Hessians](training/hessian/README.md)                |
| Adapt a model to a molecular energy gap                                                    | [DPA-ADAPT](training/adaptation/README.md)            |
| Pretrain on molecular structures                                                           | [Uni-Mol](training/unimol/README.md)                  |

## Choose a property or a client

| Goal                                           | Example                                            |
| ---------------------------------------------- | -------------------------------------------------- |
| Include magnetic moments and magnetic forces   | [Spin](properties/spin/README.md)                  |
| Predict molecular energy levels and gaps       | [Molecular properties](properties/bands/README.md) |
| Predict dipoles or polarizabilities            | [Water tensors](properties/tensors/README.md)      |
| Predict the electronic density of states       | [Spectra](properties/dos/README.md)                |
| Predict electron density on a grid             | [Grid values](properties/density/README.md)        |
| Resolve atomic electron populations by spin    | [Populations](properties/population/README.md)     |
| Evaluate a frozen water potential with the SDK | [C and C++ inference](deployment/native/README.md) |
| Evaluate a magnetic NiO model in LAMMPS        | [NiO in LAMMPS](deployment/lammps/spin/README.md)  |
| Run an i-PI simulation                         | [i-PI](deployment/ipi/README.md)                   |
