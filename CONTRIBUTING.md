# Contributing to DeePMD-kit

For help running a calculation, start with the [workflow guides](AGENTS.md#use-deepmd-kit).
Before changing the project, preparing a pull request or reviewing one,
read the [development instructions](AGENTS.md#develop-deepmd-kit) and
all three standards in full. They cover [design](.agents/skills/design-principles/SKILL.md),
[scientific and compatibility requirements](.agents/skills/project-goals/SKILL.md)
and [verification](.agents/skills/empirical-research/SKILL.md).

## Report a problem or propose a change

Search [issues](https://github.com/deepmodeling/deepmd-kit/issues) and
[discussions](https://github.com/deepmodeling/deepmd-kit/discussions)
for related work. Ask usage questions in
[Q&A](https://github.com/deepmodeling/deepmd-kit/discussions/new?category=q-a).
For a [bug report](https://github.com/deepmodeling/deepmd-kit/issues/new?template=bug-report.yml),
include the smallest shareable input, command, version and environment.
For a numerical discrepancy, give the reference, measured values and units.
Remove private data and credentials.

Use a [feature request](https://github.com/deepmodeling/deepmd-kit/issues/new?template=feature-request.yml)
to discuss changes to public behavior, input formats or physical definitions.
A concrete example helps others assess the effects on existing models.

## Work from a checkout

Create a branch from the current `master` of
[deepmodeling/deepmd-kit](https://github.com/deepmodeling/deepmd-kit).
Follow the [source installation guide](skills/deepmd-install/references/source.md)
to prepare an isolated Python environment and compiler. For a specific
device, follow the [PyTorch setup](skills/deepmd-install/references/source.md#select-a-pytorch-build)
and apply the indicated build options to the following editable install.
Run it from the repository root to include the test dependencies.

```bash
python -m pip install -e '.[test]'
```

Python edits take effect in a fresh process. Repeat the installation after
changing native code or build settings. Use a clean build directory when
changing toolchains. To check the package users receive, install the built
wheel in a separate environment and run the same operation outside the
checkout.

## Exercise the changed behavior

Start with the smallest case that could expose the failure. Use a temporary
working directory for commands that save models or logs. For example, from
the checkout root, verify the active installation and test CLI parsing.

```bash
root="$PWD"
work=$(mktemp -d)
cd "$work"
dp --version
python -c 'import deepmd; print(deepmd.__file__)'
python -m pytest -q -rs "$root/tests/python/cli/test_argument_parser.py"
```

For an editable installation, the module path should point into
`src/python/deepmd/` in your checkout. Check the selected tests and
skip reasons.

- For [model components](doc/development/create-a-model.md), compare the
  physical outputs and the gradients the task uses. To run the
  [water input](examples/quickstart/dpa4c.json) with its data, run
  `dp skills example water` from the temporary directory. Change to
  `water/` and run `dp train quickstart/dpa4c.json`.
- For [native changes](doc/development/cmake.md), build the affected
  target and run CTest in the build directory. Exercise the installed
  client. Native tests live under `tests/cpp/`, host tests under
  `tests/integration/` and shared fixtures under `tests/cases/`.
- For [CI and packaging](doc/development/cicd.md), check which tests,
  artifacts and devices were used. Reproduce the affected selection locally
  when possible.
- For [documentation](doc/README), run the strict Sphinx build and check links.
  Preview the site and run edited
  commands and code samples in the documented working directory.

Return to the repository root and remove your temporary files after
inspecting the results.

## Submit and review

The [pre-commit checks](.pre-commit-config.yaml) cover Python, native code,
documentation and build files. To enable the hooks locally, install `prek`
with `python -m pip install prek`, then run `prek install`.
Some hooks rewrite files. Review the staged changes, including any
generated edits, and exclude local data and build products.

Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
messages and pull request titles, for example
`fix(infer): preserve atom order across batches`. Push the topic branch to
[your fork](https://github.com/deepmodeling/deepmd-kit/fork) and open a
[pull request](https://github.com/deepmodeling/deepmd-kit/compare)
against `deepmodeling/deepmd-kit:master`. Explain what changes for the user
and how you verified it. Link related issues and identify any remaining
gaps.

When reviewing, trace a real input through the affected code. Give a
reproducer or the specific condition and consequence of each defect.
Distinguish required corrections from optional improvements. Check that
the results refer to the revision under review.
