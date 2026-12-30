# Continuous integration and packaging

The [Python tests](https://github.com/deepmodeling/deepmd-kit/actions/workflows/test_python.yml)
exercise the Python package. The
[native tests](https://github.com/deepmodeling/deepmd-kit/actions/workflows/test_cc.yml)
exercise the C and C++ interfaces. Review the selected jobs and skipped
cases to confirm that the relevant runtime and hardware were exercised.

## Test CUDA

A maintainer can apply the `Test CUDA` label to a pull request to trigger
[GPU tests](https://github.com/deepmodeling/deepmd-kit/actions/workflows/test_cuda.yml)
on a self-hosted runner. Check the GPU job logs for the PyTorch and CUDA
versions, device and test results.

## Packages

See [development builds](../install/easy-install-dev.md) for Python wheels
and C library artifacts.
