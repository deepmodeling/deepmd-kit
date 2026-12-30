# Installation problems

## The compiler rejects PyTorch headers

Check the compiler chosen by CMake in the configure output. The C++
standard and ABI must match the PyTorch installation used by the build.
In a fresh shell, select the desired compiler before configuring a new
build directory.

```bash
export CC=/path/to/bin/gcc
export CXX=/path/to/bin/g++
"$CXX" --version
python -c 'import torch; print(torch.__version__, torch.__file__)'
```

## CMake finds a different installation

After switching compilers, PyTorch builds or GPU toolkits, use a separate
build directory. Check `PYTORCH_ROOT` for a Python build or `Torch_DIR` for
a native build. Follow [the source installation guide](../install/install-from-source.md)
to configure and install with the selected toolchain.

## GPU freezing cannot find CUDA headers

Check that the toolkit matches `torch.version.cuda` and that the compiler
can find `cuda.h`. In a conda environment, install the matching CUDA
development headers and locate them with `find "$CONDA_PREFIX/targets" -name cuda.h`.
For a Linux x86-64 environment with the headers in `targets/x86_64-linux/include`,
set the include path before starting the job.

```bash
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
```
