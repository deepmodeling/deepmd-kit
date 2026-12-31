# Develop in a container

Open the repository in a [development container](https://code.visualstudio.com/docs/devcontainers/containers) or [GitHub Codespaces](https://docs.github.com/en/codespaces).
The container keeps its virtual environment, debug build and SDK under
`$DEEPMD_DEV` in the container user's home directory. The shell uses
`$VIRTUAL_ENV/bin/python` for the editable package and model generation.
Setup installs CPU PyTorch, MPICH, LAMMPS, CMake, prek and the test and
documentation dependencies into this environment.
See [versions.env](../tools/build/versions.env) for the default tool versions.

Run `prek run` to check staged files. To enable automatic checks, run
`prek install --install-hooks` where you commit. A bind-mounted checkout
shares Git hooks with the host. Installing hooks inside the container
requires `prek` on the host for commits made there.

From the repository root, check the CLI, confirm that Python loads the editable package from `src/python/deepmd/` and list the plugins discovered by the LAMMPS wheel.

```bash
dp --version
python -c 'import deepmd; print(deepmd.__file__)'
echo 'plugin list' | lmp -log none
```

Look for the `deepmd`, `deepspin` and `dpa4spin` pair styles.
To test the SDK plugin, set the plugin directory before starting Python.
The test checks registration of the pair and compute styles.

```bash
export LAMMPS_PLUGIN_PATH="$DEEPMD_DEV/sdk/lib/deepmd_lmp"
python -m pytest tests/integration/lammps/test_lammps_plugin.py
```

Registration alone does not load a model. Before running a model with the
SDK plugin, make the SDK, PyTorch and MPICH libraries available in this shell.

```bash
torch_libs=$(python tools/build/torch_library_path.py)
export LD_LIBRARY_PATH="$DEEPMD_DEV/sdk/lib:$torch_libs:$VIRTUAL_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Use this shell to debug the native executable or test with GDB.

```bash
site=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
gdb --args "$site/lammps/lmp" -log none
gdb --args python -m pytest -s tests/integration/lammps/test_lammps_plugin.py
```

Run `.devcontainer/setup.sh` after changing native code or dependencies.
Python source edits take effect in the next process.
