# DeePMD model deployment in LAMMPS

Read this reference when choosing a model artifact, exporting a checkpoint, or
mapping LAMMPS atom types to model elements. General simulation setup and
execution remain in `commands-and-workflow.md`.

## Choose the model artifact

A training checkpoint is not automatically a LAMMPS deployment artifact. The
`.pt` suffix also does not distinguish DPA3 from DPA4. Inspect an unfamiliar
PyTorch checkpoint before choosing an export path:

```bash
dp --pt show model.pt descriptor fitting-net type-map
```

| Model artifact                     | Deployment route                                                                  |
| ---------------------------------- | --------------------------------------------------------------------------------- |
| TensorFlow frozen `.pb`            | Use directly with a compatible `pair_style deepmd`.                               |
| Conventional PyTorch frozen `.pth` | Use directly with a compatible DeePMD-enabled LAMMPS build.                       |
| PyTorch checkpoint `.pt`           | Inspect the stored model configuration and freeze using its model-specific route. |
| AOTInductor archive `.pt2`         | Inspect its metadata and use only with a compatible DeePMD-enabled LAMMPS build.  |

Do not call a DPA4 `.pt2` archive a compressed model: DPA4 does not support
`dp compress`.

## DPA4/SeZM deployment

Choose the [inference settings](../../deepmd-python-inference/references/dpa4-freeze-policy.md)
before export. For a PyTorch Exportable checkpoint, including a native-spin
or bridged energy model, run

```bash
dp --pt-expt freeze -c model.ckpt.pt -o frozen_model.pt2
```

For a single-precision PyTorch DPA4/SeZM energy checkpoint without spin or
zone bridging, use `dp --pt freeze` with the same arguments. Both commands
export a PyTorch Exportable graph for the target device. For a multi-task
checkpoint, add `--head SELECTED_BRANCH`. Keep the default communication
settings for multi-rank runs.

Create and consume the archive on the same target physical compute node and
allocation: inspect the native checkpoint -> freeze `.pt2` -> `run 0` -> bounded
MD -> production. Do not freeze in job or node A and move the archive to B unless
portability has been independently validated for that exact device and toolchain.

## DPA4C deployment

DPA4C uses PyTorch Exportable. CUDA export automatically selects level 2
acceleration. Choose the precision settings before export.

```bash
export DP_TF32_INFER=0
export DP_AMP_INFER=0
dp --pt-expt freeze -c model.ckpt.pt -o frozen_model --lower-kind graph
dp --pt-expt compress -i frozen_model.pt2 -o compressed_model.pt2
```

Validate the accuracy and stability of reduced-precision settings before
production molecular dynamics.

Create and consume DPA4C archives on the same target physical compute node and
allocation: inspect the native checkpoint -> freeze `.pt2` -> compress `.pt2`
when used -> `run 0` -> bounded MD -> production. Do not export in job or node A
and move the archive to B unless portability has been independently validated
for that exact device and toolchain.

A basic energy-model input uses:

```lammps
atom_style      atomic
atom_modify     map yes
read_data       data.system

pair_style      deepmd frozen_model.pt2
pair_coeff      * * O H
```

Set `atom_modify map yes` before `read_data`. Use `pair_style deepmd` for
ordinary energy models. For native-spin DPA4 or DPA4C models, use
`units metal`, `atom_style spin` and `pair_style dpa4spin`.

## Atom-type mapping

LAMMPS atom types, dataset type indices, and model types are separate namespaces.
Inspect the artifact's ordered type map, for example with
`dp --pt show model.pt type-map`, and treat element identity as the bridge.
For DeePMD data with `type_map.raw`, decode each zero-based `type.raw` index
through that ordered map. Without `type_map.raw`, require provenance that dataset
indices already follow the candidate model's ordered type map. Fail closed when
neither contract is established; do not reuse a dataset integer as a LAMMPS type.

Use compact one-based LAMMPS types for the elements present in the structure and
write the same element order in masses, `pair_coeff`, and dump metadata:

```lammps
mass            1 15.999
mass            2 1.008
pair_coeff      * * O H
dump            1 all custom 100 traj.lammpstrj id type element x y z
dump_modify     1 element O H sort id
```

Here LAMMPS type 1 maps to `O` and type 2 maps to `H`. `dump_modify ... element`
labels each local type with that same mapping, while `sort id` gives a stable
per-frame atom order. Do not sort atoms by element or model type-map position.
Require that:

- every LAMMPS atom type has a mass;
- every mapped element is supported by the inspected model type map;
- `pair_coeff`, masses, and dump element labels share one LAMMPS type order;
- the structure's atom and species counts are unchanged during conversion.

An implicit `pair_coeff * *` is acceptable only when the model and LAMMPS type
orders have been verified to match. Prefer explicit element names for auditable
workflows.

## LAMMPS data and box checks

- The first line of a LAMMPS data file is a title and is skipped by `read_data`;
  place the actual header counts after it.
- Put `atom_modify map yes` before `read_data` for the documented DPA4 route.
- For a restricted triclinic box, preserve the tilt mapping `xy = b_x`,
  `xz = c_x`, and `yz = c_y`; never write `c_z` or `lz` into `yz`.
- After conversion, compare atom count, species counts, and box volume with the
  source structure before running dynamics.

## Pre-production validation

1. Confirm the model loads without format or backend errors.
1. Keep DPA4/DPA4C export, `run 0`, canary, and production on the same target
   physical compute node and allocation unless artifact portability is proven.
1. For multi-rank execution, validate `run 0` with the intended MPI rank count.
1. Stage `run 0` -> short NVE when physically appropriate -> short requested
   ensemble -> production; do not jump from a successful load to a long run.
1. Require finite thermodynamics, stable atom count, and no mapping, box, or
   lost-atom errors. Exit code zero alone is not a passed canary.
1. Require early temperature, pressure, and controlled variables to remain
   physically compatible with the initial state and requested ensemble.
1. Preserve the generated data and input files, model path and SHA256, runtime
   identity, command, complete log, and true exit code.

## References

- [DPA4 export and LAMMPS](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4.html)
- [DPA4C export and LAMMPS](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4c.html)
- [DeePMD-kit LAMMPS commands](https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/lammps-command.html)
