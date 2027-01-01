# Archived Hessian labels

Use the RHF systems in `examples/datasets/hessian-rhf/` for the
[Hessian example](../../training/hessian/README.md). The original forces
and Hessians in this archive fail the rotational consistency check for
isolated molecules. Their calculation settings and sign conventions are
unknown.

Each system retains its original files. The atom types are stored as
`type.raw.orig` so that recursive searches skip both systems. To inspect
the original data with a DeePMD reader, copy a system outside the training
data directories and rename `type.raw.orig` to `type.raw` in that copy.
