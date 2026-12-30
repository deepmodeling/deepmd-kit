# Find the matching installation instructions

Use the requested checkout first. Record its commit and read the relevant files at that revision.

| Decision                                         | Source                                                                                                           |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Which release packages and extras are available? | `doc/install/easy-install.md` and `pyproject.toml`                                                               |
| How do I build the Python package or native SDK? | `doc/install/install-from-source.md`, `backend/` and `source/CMakeLists.txt`                                     |
| Which LAMMPS build and plugin options match?     | `doc/install/install-lammps.md` and the selected LAMMPS source                                                   |
| Which PyTorch distribution supports the device?  | [PyTorch installation selector](https://pytorch.org/get-started/locally/) and the DeePMD-kit version constraints |

For a published version, identify the tag on the [release page](https://github.com/deepmodeling/deepmd-kit/releases). Use the corresponding version under `https://docs.deepmodeling.com/projects/deepmd/en/`. If a page is missing, read the source file at that tag or commit in the [official repository](https://github.com/deepmodeling/deepmd-kit) or the [official mirror](https://gitee.com/deepmodeling/deepmd-kit).

Confirm the selected ref exists and the page contains the installation instructions. Check package versions, wheel tags, toolkit support and build settings against that same ref. When documentation and a local development checkout differ, state which revision the instructions cover. Keep user-provided paths and refs as separate arguments when invoking tools.
