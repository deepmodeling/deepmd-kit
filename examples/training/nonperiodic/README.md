# Batch isolated molecules of different sizes

Run from `examples/`. Each system in `datasets/combustion` contains an
empty `nopbc` file beside `type.raw` and `type_map.raw`. This tells
DeePMD-kit to compute distances without periodic images. The sets
contain coordinates, energies and forces and need no cell.

The files do not specify molecular charge or spin multiplicity. The
example uses DPA4C without those inputs. For a conditioned model,
obtain the electronic states used to compute the labels. Neutral
`C3H3O4` and `C4H3O1` have odd electron counts and cannot use the
DPA4.5 neutral-singlet default.

```sh
dp train training/nonperiodic/input.json -o nonperiodic.out.json &&
dp test -m nonperiodic/model.ckpt-2.pt -s datasets/combustion
```

[The DPA4C Nano input](input.json) uses `mixed:4` to draw four frames
per batch. The three systems have equal sampling probabilities and
contain 7, 8 and 10 atoms per frame. A batch can include more than one
atom count. Check that the training summary lists all three systems with
periodicity disabled. The test should report finite energy and force
errors across 2,062 frames (1,562, 15 and 485 for 7, 8 and 10 atoms,
respectively).

The data are a small subset from J. Zeng, L. Cao, M. Xu et al.,
[Complex reaction processes in combustion unraveled by neural network-based molecular dynamics simulation](https://doi.org/10.1038/s41467-020-19497-z),
*Nature Communications* 11, 5713 (2020). Use the full dataset and
independent validation for scientific work.
