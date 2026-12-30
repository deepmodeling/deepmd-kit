# Contributing to DeePMD-kit

Before starting development, preparing a pull request or reviewing a change,
read [AGENTS.md](AGENTS.md) and all three linked guides in full.
These standards apply to contributors and their coding agents.

- [Design principles](.agents/skills/design-principles/SKILL.md) help locate
  the component that owns a decision.
- [Project goals](.agents/skills/project-goals/SKILL.md) identify the user
  results and scientific guarantees to preserve.
- [Empirical research](.agents/skills/empirical-research/SKILL.md) explains
  how to distinguish competing explanations with a focused check.

Use the examples and checks relevant to your change.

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
Follow the [source installation guide](doc/install/install-from-source.md)
to prepare an isolated Python environment, install a compatible PyTorch
build and set up your compiler. From the repository root, point the
extension build at that PyTorch installation and install the checkout
in editable mode with the test dependencies.

```bash
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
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
`python/deepmd/` in your checkout. Check the selected tests and skip reasons.
Remove your temporary files after inspecting the results.

- For [model components](doc/development/create-a-model.md), compare the
  physical outputs and the gradients the task uses. Start from the
  [water input](examples/quickstart/dpa4c.json).
- For [native changes](doc/development/cmake.md), build the affected
  target and exercise its consumer. Run host tests under `tests/integration/`
  for changes to simulation interfaces.
- For [CI and packaging](doc/development/cicd.md), check which tests,
  artifacts and devices were used. Reproduce the affected selection locally
  when possible.
- For [documentation](doc/README), build and preview the site. Run edited
  commands and code samples in the documented working directory.

## Submit and review

Return to the repository root. The [pre-commit checks](.pre-commit-config.yaml)
cover Python, native code, documentation and build files. Use `prek install`
to enable the hooks locally. Some hooks rewrite files. Review the staged
changes, including any generated edits, and exclude local data and build
products.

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
