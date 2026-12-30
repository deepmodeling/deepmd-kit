# Contributing to DeePMD-kit

We welcome bug reports, code, documentation, examples and reviews. You can
also help by answering questions or reproducing a reported problem.

## Choose a starting point

Search [issues](https://github.com/deepmodeling/deepmd-kit/issues) and
[discussions](https://github.com/deepmodeling/deepmd-kit/discussions) for
related work. Add new evidence to an existing thread when possible.

- Ask how to install, configure or use DeePMD-kit in [Q&A](https://github.com/deepmodeling/deepmd-kit/discussions/new?category=q-a).
- [Report a bug](https://github.com/deepmodeling/deepmd-kit/issues/new?template=bug-report.yml)
  when a command fails or a result differs from what you expect. Include the
  smallest input and command you can share. For a numerical discrepancy, give
  the reference, measured values and units.
- [Request a feature](https://github.com/deepmodeling/deepmd-kit/issues/new?template=feature-request.yml)
  to propose a capability, input parameter or output.
- [Report a documentation or project issue](https://github.com/deepmodeling/deepmd-kit/issues/new?template=generic-issue.yml)
  for a broken link, missing explanation or maintenance task.

Remove credentials and private data from logs and examples. For a change that
affects a public interface or a shared model definition, discuss the intended behavior
with maintainers before investing in a large implementation.

## Set up a development branch

[Fork the repository](https://github.com/deepmodeling/deepmd-kit/fork).
Replace `YOUR-USERNAME` with your GitHub username and choose a branch name
that describes the change.

```bash
git clone https://github.com/YOUR-USERNAME/deepmd-kit.git
cd deepmd-kit
git remote add upstream https://github.com/deepmodeling/deepmd-kit.git
git fetch upstream
git switch --no-track -c fix-model-loading upstream/master
```

If you already have a checkout, check your remotes with `git remote -v` and
start from the fetch step.

Follow the [source installation guide](doc/install/install-from-source.md)
to select a compatible PyTorch installation and compiler. For Python
development, install the checkout in an isolated environment.

```bash
python -m pip install -e '.[torch,test]'
```

See the [Python CI workflow](.github/workflows/test_python.yml) for the tested
environments. When changing shared model code, also exercise the
[NumPy reference](doc/install/install-from-source.md#numpy-reference)
without PyTorch installed.

## Make and verify the change

Keep each pull request focused on one behavior or design change. Follow the
[coding conventions](doc/development/coding-conventions.rst) and update
affected documentation and examples. For model changes, see
[developing a model component](doc/development/create-a-model.md) for
registration, training and numerical checks. For a bug fix, include a
regression case that fails on the original behavior.

Choose tests that exercise the changed code. For example, from the repository
root, run the argument parser tests after changing CLI options.

```bash
python -m pytest -q -rs source/tests/common/test_argument_parser.py
```

Use the [repository guide](AGENTS.md) to locate related tests. Check that
the relevant cases ran. For native and GPU changes, consult the
[C++](.github/workflows/test_cc.yml) and [CUDA](.github/workflows/test_cuda.yml)
workflows.

To preview the documentation, check the [build prerequisites](doc/README),
then follow the commands there in a separate environment.

The [pre-commit hooks](.pre-commit-config.yaml) check several languages and
can rewrite files. You can install them with `prek install`. Review any fixes
before committing.

When using a coding agent, give it the expected behavior, a small example and
any constraints the change must respect. Review the entire diff, including
generated tests. Check that the tests would detect the original problem.
Be ready to explain the change and reproduce the results you report.

## Open a pull request

Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
messages and pull request titles. The scope is optional. Examples include
`fix(infer): preserve atom order across batches` and `docs: clarify model loading`.

Stage the intended files, review the staged diff and push your branch to your
fork. For the example branch above, replace the paths and message as needed.

```bash
git add -- path/to/implementation path/to/test
git diff --cached
git commit -m "fix(infer): preserve atom order across batches"
git push -u origin fix-model-loading
```

Open a [pull request](https://github.com/deepmodeling/deepmd-kit/compare)
against `deepmodeling/deepmd-kit:master`. Describe the problem, the change
and any compatibility impact. Link related issues. List the commands you ran,
the results and any checks you could not run. For performance claims, include
the workload, hardware, precision and comparable before-and-after measurements.

Respond to review comments and push follow-up commits to the same branch.
For GPU coverage, a maintainer with labeling permission can trigger the
`Test CUDA` workflow on the pull request.

For project correspondence, contact [DeepModeling](mailto:deepmodeling@deepmodeling.com).
