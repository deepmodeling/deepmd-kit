# Working on DeePMD-kit

Use [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style and pull requests.
Start from the command or API in the report. Identify the backend, model and input format,
then follow the call through the current checkout.

## Locate the change

| Change                         | Start with                                                       | Check first                                                |
| ------------------------------ | ---------------------------------------------------------------- | ---------------------------------------------------------- |
| CLI and backend selection      | `deepmd/main.py`, `deepmd/backend/`, `deepmd/entrypoints/`       | `source/tests/common/` and the selected backend            |
| Input options and presets      | `deepmd/utils/argcheck.py`, then the definition and its consumer | Schema, defaults and examples in `source/tests/common/`    |
| Models and derivatives         | `deepmd/dpmodel/` and the backend implementation                 | `source/tests/common/dpmodel/`, `source/tests/consistent/` |
| Data and training              | `deepmd/data/`, the backend trainer and the selected loss        | Batch contents, a training step and restart behavior       |
| Inference and export           | `deepmd/infer/` and the backend loader and exporter              | `source/tests/infer/` and backend inference tests          |
| Native libraries and operators | `source/lib/`, `source/op/`, `source/api_cc/`, `source/api_c/`   | Component tests and the calling backend                    |
| MD integrations                | `source/lmp/`, `source/ipi/`                                     | `source/lmp/tests/`, `source/ipi/tests/`                   |
| Build and packaging            | `pyproject.toml`, `backend/`, `source/CMakeLists.txt`            | Install and load the affected artifact in a clean process  |

For implementation examples, see [adding a descriptor](.github/skills/add-descriptor/SKILL.md)
and [debugging gradients](.github/skills/debug-gradient-flow/SKILL.md).
The [user skills](skills/) cover installation, training and inference workflows.

## Keep behavior consistent

- Check [backend support](doc/backend.md) before changing a shared interface.
  `--pt` and `--pt-expt` select different implementations. Both can read files
  named `.pt`. Use the backend registry to identify the model format.
- Put shared model math in `deepmd/dpmodel/` when it can use the Array API.
  Keep framework registration, compilation and device kernels in their backend.
  Shared imports must work without optional frameworks.
- Trace each new option from its definition through normalization to the code
  that consumes it. Check the default, an explicit override and the generated
  input documentation. Update affected callers when a signature changes.
- Preserve frame and atom order, units, dtype, device and gradient flow.
  Keep missing labels distinct from zero values. When changing batching,
  compare single-frame and batched results, including padding where supported.

## Verify the affected path

Start with a focused test that can expose the failure. For a bug fix, reproduce
it before the change when possible. Extend an existing case when it exercises
the same behavior.

- For shared behavior, check the reference and affected backends on identical
  inputs and weights. See `source/tests/universal/` for physical invariants.
  Inspect skips and confirm that the intended backend ran.
- For forces and virials, check derivatives against a suitable reference.
  For force training, also compare parameter gradients through the force loss.
- For checkpoint changes, compare a resumed step with uninterrupted training.
  For export changes, reload the artifact and compare the requested outputs
  through the public API.
- For native changes, rebuild the affected targets and confirm which libraries
  and device the process actually used.
- For performance changes, verify the optimized path ran. Match inputs, precision
  and hardware. Report startup time, steady-state time and peak memory separately.

Use a scratch directory for generated models and training outputs. Some tests
replace files in their working directory. Review the final diff and report
the checks run, their results and any unverified paths.

## Before committing

- **ALWAYS follow conventional commit format**: All commit messages and PR titles must use conventional commit specification (`type(scope): description`)
