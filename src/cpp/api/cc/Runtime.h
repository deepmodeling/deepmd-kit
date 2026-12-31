// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <memory>
#include <string>

namespace deepmd {
class DeepPotBackend;
class DeepSpinBackend;
class DeepTensorBackend;

// The SDK and runtime exchange C++ objects. The entry point version covers
// both this table and the virtual interfaces of the returned models.
struct Runtime {
  std::shared_ptr<DeepPotBackend> (*load_potential)(const std::string&, int);
  std::shared_ptr<DeepSpinBackend> (*load_spin)(const std::string&, int);
  std::shared_ptr<DeepTensorBackend> (*load_tensor)(const std::string&, int);
};

#ifdef _GLIBCXX_USE_CXX11_ABI
constexpr int kRuntimeCxxAbi = _GLIBCXX_USE_CXX11_ABI;
#else
constexpr int kRuntimeCxxAbi = -1;
#endif

const Runtime& model_runtime(const std::string& model,
                             const std::string& file_content);
}  // namespace deepmd

extern "C" const deepmd::Runtime* deepmd_model_runtime_v1(int cxx_abi) noexcept;
