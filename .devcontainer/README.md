# Develop in a container

Open the repository in a [development container](https://code.visualstudio.com/docs/devcontainers/containers)
or [GitHub Codespaces](https://docs.github.com/en/codespaces).
Setup creates a Python 3.13 environment with CPU PyTorch, MPICH, CMake,
prek and the test and documentation dependencies. It builds the native CPU
library once for the editable package and the SDK. The environment, debug
build and SDK installations live under `$DEEPMD_DEV`.

From the repository root, check that the CLI runs, that Python resolves
the editable package to `src/python/deepmd/` and that the installed guides
are available.

```bash
dp --version
python -c 'import deepmd; print(deepmd.__file__)'
dp skills list
python -m pytest tests/integration/packaging/wheel/test_build_backend.py
```

Use the SDK prefix printed by setup as `CMAKE_PREFIX_PATH` when configuring
a native client. Each linked build has its own installation prefix.
For an external LAMMPS plugin or the i-PI client, start with
`dp skills read deepmd-install`.

Run `.devcontainer/setup.sh` after changing native code, dependencies,
entry points or packaged resources. Python source edits take effect in a
fresh process.

Run `prek run` to check staged files. To enable automatic checks, run
`prek install --install-hooks` where you commit. A bind-mounted checkout
shares Git hooks with the host. Installing hooks inside the container
requires `prek` on the host for commits made there.
