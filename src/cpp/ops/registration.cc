// SPDX-License-Identifier: LGPL-3.0-or-later
#include "registration.h"

#include <ATen/Context.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/library.h>

#ifdef DEEPMD_TORCH_HAS_CUDA
#include <torch/custom_class.h>
#endif

namespace deepmd {
namespace {

using c10::DispatchKey;
using torch::Library;

// A DEF registration claims its namespace in the shared PyTorch dispatcher.
// Independent copies of the library cannot both acquire it, even when their
// process-local initialization guards are distinct. Destruction unwinds every
// completed registration if a later one fails.
struct Operators {
  Library definitions{Library::DEF, "deepmd", std::nullopt, __FILE__, __LINE__};
  Library host{Library::DEF, "deepmd_export", std::nullopt, __FILE__, __LINE__};
  Library cpu{Library::IMPL, "deepmd", DispatchKey::CPU, __FILE__, __LINE__};
  Library host_cpu{Library::IMPL, "deepmd_export", DispatchKey::CPU, __FILE__,
                   __LINE__};
  Library autograd{Library::IMPL, "deepmd", DispatchKey::Autograd, __FILE__,
                   __LINE__};
#ifdef DEEPMD_TORCH_HAS_CUDA
  Library training{Library::DEF, "deepmd_train", std::nullopt, __FILE__,
                   __LINE__};
  Library cuda{Library::IMPL, "deepmd", DispatchKey::CUDA, __FILE__, __LINE__};
  Library host_cuda{Library::IMPL, "deepmd_export", DispatchKey::CUDA, __FILE__,
                    __LINE__};
#endif

  Operators() {
    // A third-party fragment may define a schema or kernel without claiming
    // the namespace. PyTorch otherwise permits replacing existing kernels.
    for (const auto& op : c10::Dispatcher::singleton().getAllOpNames()) {
      const auto ns = op.getNamespace();
      TORCH_CHECK(
          ns != "deepmd" && ns != "deepmd_export" && ns != "deepmd_train",
          "DeePMD operator already registered: ", op.name);
    }
#ifdef DEEPMD_TORCH_HAS_CUDA
    TORCH_CHECK(
        !torch::getCustomClass("__torch__.torch.classes.deepmd.GraphSession"),
        "DeePMD GraphSession is already registered.");
#endif
    define_graph(definitions);
    define_fitting(definitions);
    define_dpa4c(definitions);
    define_long_range(definitions);
    define_exchange(definitions);
    define_host_exchange(host);
    register_tabulation(definitions);
    register_cpu_graph(definitions);
    register_cpu_fitting(definitions);
    register_cpu_dpa4c(definitions);
    register_cpu_neighbors(cpu);
    register_cpu_frames(cpu);
    register_cpu_matrix(cpu);
    register_cpu_transport(cpu);
    register_exchange(cpu);
    register_host_exchange(host_cpu);
    register_graph_autograd(autograd);
    register_long_range_autograd(autograd);
#ifdef DEEPMD_TORCH_HAS_CUDA
    register_exchange(cuda);
    register_host_exchange(host_cuda);
    register_cuda_operators(definitions, cuda, autograd, training);
#endif
    configure_cpu_allocator();
  }
};

}  // namespace

void register_operators() {
  static const Operators operators = [] {
    // Check the loaded runtime before constructing any dispatcher objects.
    TORCH_CHECK(aoti_torch_abi_version() == TORCH_ABI_VERSION,
                "Expected LibTorch ", TORCH_VERSION,
                " with the same ABI as the installed DeePMD library.");
#ifdef DEEPMD_TORCH_HAS_CUDA
    TORCH_CHECK(at::Context::hasCUDART() &&
                    at::Context::versionCUDART() == DEEPMD_TORCH_CUDART,
                "Unexpected LibTorch CUDA runtime version.");
#else
    TORCH_CHECK(!at::Context::hasCUDART(), "Expected CPU LibTorch.");
#endif
    return Operators{};
  }();
}

}  // namespace deepmd
