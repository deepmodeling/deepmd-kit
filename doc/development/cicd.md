# Reproduce a CI check

Find the candidate commit and the selected jobs in the
[validation workflow](https://github.com/deepmodeling/deepmd-kit/actions/workflows/ci.yml).
A documentation-only change can skip the build and test suites. To inspect
the selection for a committed change, run the following from the repository
root. Replace `HEAD~1` with the base commit of the change.

```bash
python tools/ci/changes.py HEAD~1 HEAD
```

The result `full=true` selects Python, native, SDK and package validation.
An unknown base also selects full validation. CUDA runs have an additional
trigger. Check their status separately.

## Reproduce a Python shard

The Python job in the validation workflow
builds a wheel, collects test IDs and records their assignment in `plan.json`.
Each shard installs the matching wheel and checks its collection against
that plan before execution.

To investigate an individual failure, install the same wheel and test
dependencies. Run `python -m pytest -q -rs` with the failing test ID from
the checkout root, or use an absolute test path in a scratch directory
for tests that write files. Match the job's device and environment.

To check the assignment itself, run this small two-shard example from the
checkout root in a development environment.

```bash
root="$PWD"
work=$(mktemp -d) &&
cd "$work" &&
mkdir plan &&
split="$root/tools/ci/ci_split.py" &&
suite="$root/tests/python/cli/test_argument_parser.py" &&
python "$split" collect plan 2 "$suite" -q &&
python "$split" run plan 1 "$suite" -q &&
python "$split" run plan 2 "$suite" -q &&
python "$split" merge plan
```

Keep the pytest arguments identical for collection and execution. The
number after the plan directory sets the maximum shard count for `collect`
and the one-based shard index for `run`. Tests sharing a module fixture
stay together. A small selection can therefore produce fewer shards than
requested. Run each group listed in `plan/plan.json` once. The merge
checks coverage against the plan and reports passes, skips and durations.

Inspect `plan/shard-*.json` for skip reasons and `plan/plan.json` for
modules skipped during collection. A missing test ID can indicate a
changed dependency or a different test selection. Recollect after
resolving the difference.

## Check the build and device

For a [native test](cmake.md), compare the SDK, runtime and generated
models with the failing job. A coverage build, a sanitizer build and a
release build use different compiler settings. Reproduce the configuration
that failed.

A maintainer can request [CUDA tests](https://github.com/deepmodeling/deepmd-kit/actions/workflows/test_cuda.yml)
on a pull request with the `Test CUDA` label. Inspect the actual Python,
native and compiled training jobs for that revision. For distributed
tests, check the rank count and each process's device. A skipped job
provides no evidence for its hardware path.

Put Python MPI cases in `tests/integration/mpi/`. Mark them with `mpi` and
the appropriate `mpi_cpu` or `mpi_cuda` marker. The MPI job runs four ranks
and requires a different GPU for each CUDA rank. Keep non-MPI multi-GPU
checks in `tests/integration/distributed/`, such as the two-device Vesin
test in `test_vesin.py`.

For a packaging change, inspect the installed wheel's metadata, entry
points and native libraries from outside the checkout. Exercise the
affected command in a fresh environment. For an SDK change, build and
run an [external client](cmake.md#verify-an-installed-sdk).
