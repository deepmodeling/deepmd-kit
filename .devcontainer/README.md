# DeePMD-kit development container

Open the repository in a [development container](https://code.visualstudio.com/docs/devcontainers/containers) or [GitHub Codespaces](https://docs.github.com/en/codespaces).

The container installs DeePMD-kit in editable mode in `.venv` with CPU PyTorch, LAMMPS, MPICH, CMake, prek, and the test and documentation dependencies.
The native SDK in `dp` uses the same PyTorch installation.

## Run LAMMPS

The launchers load the LAMMPS plugin from the SDK.

| Task             | Command                    | Debug with GDB                 |
| ---------------- | -------------------------- | ------------------------------ |
| Run a simulation | `.devcontainer/lmp`        | `.devcontainer/gdb_lmp`        |
| Run tests        | `.devcontainer/pytest_lmp` | `.devcontainer/gdb_pytest_lmp` |

Append the usual LAMMPS or pytest arguments to the command.

## Rebuild

Run `.devcontainer/build_py.sh` to refresh the Python environment.
Run `.devcontainer/build_cxx.sh` to rebuild the native SDK after changing its source or PyTorch version.
