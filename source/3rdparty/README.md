# 3rd-party source codes

| Name             | Repository                         | Version | License |
| ---------------- | ---------------------------------- | ------- | ------- |
| json             | https://github.com/nlohmann/json   | 3.9.1   | MIT     |
| Implib.so        | https://github.com/yugr/Implib.so  | 0ddaa71 | MIT     |
| coverage_plugins | https://github.com/pytorch/pytorch | 2.2.0   | BSD-3   |

The CUDA runtime loader uses the x86-64, AArch64 and ARM templates from Implib.so. CMake selects the host architecture for the generator and its input dependencies.
