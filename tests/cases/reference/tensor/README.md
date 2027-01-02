# Dipole and polarizability reference

`case.json` contains one periodic water frame and float64 predictions from the CPU PyTorch models at `ff78ea25652927d55a888ba6c433073aba02a125` (PyTorch 2.13.0, NumPy 2.3.5). The two model files contain portable array records, including the model definitions, weights and normalization statistics. Decode the `model` arrays with `read_weights` from `tests.cases.reference.inference.weights`, load the weights with `BaseModel.deserialize` and restore the recorded neighborhood rule.

## Reproduce the models

- `dipole.json` uses the weights of `deepdipole_pt.pth` and the coordinates from `test_deepdipole_pt.cc` at the reference revision. The scripted model supplies the values and derivatives through `forward` and `forward_lower` with `do_atomic_virial=True`. Its six atomic vectors and their sum match the C++ test within its absolute tolerance of `1e-6`.
- `polar.json` uses the untrained `PolarModel` built from the recorded definition, with seed 1 for the descriptor and fitting networks. The two output bias matrices have diagonals (0.5, 1, 1.5) and (0.125, 0.25, 0.375) and zero off-diagonal entries. The fitting network predicts a full matrix. The diagonal shift uses one third of the bias trace times the type scale. This model predicts atomic and global polarizabilities without derivatives.

Both models use a 4 Å cutoff and type order O, H. The atomic tensors include all six atoms in input order. The two oxygen atoms contribute to the global sum. Hydrogen rows are zero, but hydrogen neighbors can have nonzero dipole derivatives. In both C++ fixtures, `sel_types()` reports both type indices because the returned array includes every row. The portable models select type 0 for labels, so `mask` selects the two oxygen atoms.

## Inputs and outputs

Coordinates and cell rows are in Å. Add one leading frame axis for batched calls. For the external neighbor list, form the eleven positions as `coord[mapping] + shifts @ box` and their types as `atype[mapping]`. The first six sites are local. Each row of `nlist` contains extended indices within the cutoff, padded with −1. The same local atomic and global tensors apply to both calls.

| Field                            | Shape without frame axis | Meaning                                                                   |
| -------------------------------- | ------------------------ | ------------------------------------------------------------------------- |
| `dipole`, `global_dipole`        | (6, 3), (3,)             | Atomic vectors and their sum in X, Y, Z order                             |
| `polar`, `global_polar`          | (6, 9), (9,)             | Atomic matrices and their sum in XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ order |
| `force`, `extended_force`        | (3, 6, 3), (3, 11, 3)    | Negative coordinate derivative of each global dipole component            |
| `virial`                         | (3, 9)                   | Negative deformation derivative of each global dipole component           |
| `atom_virial`, `extended_virial` | (3, 6, 9), (3, 11, 9)    | Atomic contributions to the virial in the same matrix order               |

For a prediction session, compare `dipole_force`, `dipole_virial` and `dipole_atom_virial` with `force`, `virial` and `atom_virial`, respectively. Flatten the two Cartesian axes of each virial before comparison. The derivative arrays here follow the public component-first layout. Swap the site and component axes of the model's derivative arrays before comparison. Reshaping alone interleaves components from different atoms. Sum extended derivatives by `mapping` to recover local derivatives. The atomic virials sum to `virial`.

For a deformation matrix F, transform both coordinates and cell rows by right multiplication with Fᵀ. The virial entry at row i, column j is the negative derivative with respect to Fᵢⱼ at the identity. Central differences of all coordinates and deformation entries with steps `1e-5` and `5e-6` check the sign and axis order. Use Å for coordinate steps and dimensionless increments for deformation.

Tensor values use their respective label units. Coordinate derivatives use dipole units per Å, and virials use dipole units. The two models specify no physical units for the tensor values. Compare LAMMPS atomic rows directly with the reference by atom ID minus one in both metal and SI units. Convert the coordinates and cell to the chosen LAMMPS length unit.
