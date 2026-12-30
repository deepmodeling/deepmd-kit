# Diagnose an installation failure

Keep the first complete error and identify which stage failed. Change one variable and repeat the smallest check that distinguishes the suspected cause. Preserve the existing checkout, caches and installed environments.

## Version or package unavailable

Check the requested version, platform, architecture and package index against the [matching instructions](official-docs.md). Verify the exact release asset or wheel tag and its published checksum where available. A similarly named build can target a different Python or accelerator runtime.

## The CLI and Python use different installations

Run the following checks in the selected environment outside the source tree.

```bash
python -c "import sys, deepmd; print(sys.executable, sys.prefix, deepmd.__file__)"
python -m pip --version
python -m pip check
command -v dp
dp --version
```

Compare the interpreter prefix, package path and command location. Check `PYTHONPATH`, editable installs and shell activation before reinstalling. In a container, repeat the checks inside the selected image with the intended device exposed.

## PyTorch or the requested device is unavailable

Test importing PyTorch separately from loading the DeePMD-kit operators. For an accelerator, check host visibility, the PyTorch build and a real tensor operation on the selected device. Compare the driver, compiler toolkit and packaged runtime using the compatibility instructions for those versions. When an optional operator library fails independently, inspect its own dependencies.

## A source build fails

Check the commit, compiler, build isolation, PyTorch headers and libraries, accelerator toolkit, disk space and memory. Confirm the actual CMake source and install prefix. Use a fresh build directory if an existing one caches another toolchain or source. Reduce compilation parallelism when the build exceeds available memory.

For a CUDA source build, verify that the selected PyTorch installation can use the intended device and that `CUDA_HOME` names the compiler toolkit. For LAMMPS Kokkos support, verify the LAMMPS version, enabled execution space and supported architecture before rebuilding.

## A native library or LAMMPS plugin fails to load

Inspect dependencies with `ldd` on Linux or `otool -L` on macOS. Run a linked client to check actual resolution of the libraries. Compare the selected prefix, library versions and ABI with the build configuration before adjusting loader paths.

For LAMMPS, check built-in styles with `-h` or issue `plugin list` after plugin loading. Verify the exact required pair style. If the style exists but model loading fails, check the archive, target device and runtime versions. Exercise `run 0` with the intended process count.

## Report a blocker

State the version, environment, failed command and first actionable error. Identify what succeeded and what remains unverified. For a permissions or resource limit, record the operation and resource required before considering a different installation prefix or toolchain.
