# CI/CD

<!-- TODO: To be written... -->

## CI

<!-- TODO: To be written... -->

### Test CUDA

`Test CUDA` action runs tests on a self-hosted runner with the NVIDIA card. It is not triggered by every PR. The developer who has the permission to manage the label can apply the label `Test CUDA` to a PR to trigger this action.

The eager Python tests use PyTorch 2.10. A separate job uses PyTorch 2.11 to compare compiled training with eager training on the same GPU.

## CD

GitHub Actions is used to build pre-compiled packages for each commit. See the [Easy install the latest development version](../install/easy-install-dev.md) section to learn how to install the latest development version.
