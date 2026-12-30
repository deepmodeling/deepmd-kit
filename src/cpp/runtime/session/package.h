// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Runtime.h"
#include "common.h"
#include "session/archive.h"

namespace deepmd::runtime {

template <class Evaluate>
auto translate_error(Evaluate&& evaluate) {
  try {
    return evaluate();
  } catch (const deepmd_exception&) {
    throw;
  } catch (const std::exception& error) {
    throw deepmd_exception("DeePMD-kit model runtime error: " +
                           std::string(error.what()));
  }
}

// The reader lives only while the selected runtime binds the archive.
// A model retains its compiled programs and any nested files they use.
class ModelPackage {
 private:
  using Loader = torch::inductor::AOTIModelPackageLoader;
  const std::string path_;
  torch::Device device_{torch::kCPU};

 public:
  ArchiveReader archive;
  const JsonValue metadata;
  const ProgramMetadata program;

  ModelPackage(const std::string& model, int rank)
      : path_(model),
        archive(path_),
        metadata(read_metadata(archive)),
        program(metadata) {
    // AOTInductor resolves custom operators when loading the program.
    load_op_library();
    if (program.cuda) {
      const int count = static_cast<int>(torch::cuda::device_count());
      if (!count) {
        throw deepmd_exception(
            "The model " + model +
            " was compiled for a CUDA device, and no CUDA device is available; "
            "freeze it on the CPU to run it there.");
      }
      if (rank < 0) {
        throw deepmd_exception("The GPU rank must be nonnegative.");
      }
      const int index = rank % count;
      device_ = torch::Device(torch::kCUDA, index);
      // Torch owns the program's device, independently of the toolchain
      // selected for the standalone numerical library.
      c10::impl::VirtualGuardImpl(device_.type()).setDevice(device_);
      std::cout << "load model from: " << model << " to gpu " << index
                << std::endl;
    } else {
      std::cout << "load model from: " << model << " to cpu" << std::endl;
    }
  }

  const torch::Device& device() const { return device_; }

  // CUDA graph capture requires an event-free runner. Its owner serializes
  // all evaluations of the program, including replays.
  std::unique_ptr<Loader> load_program(bool single_threaded) const {
    auto loader = std::make_unique<Loader>(path_, "model", single_threaded, 1,
                                           device_.index());
    const auto target = loader->get_metadata().at("AOTI_DEVICE_KEY");
    if (target != (program.cuda ? "cuda" : "cpu")) {
      throw deepmd_exception(
          "The .pt2 program_layout.device does not match the compiled target " +
          target + ".");
    }
    configure_threads();
    return loader;
  }

  // Virtual sites occupy a second type block. Device and host assembly use
  // the same table, with a final sentinel row and column for padding.
  std::vector<int> load_pair_exclusions(at::Tensor& table) const {
    const auto pairs = metadata.value("pair_exclude_types",
                                      std::vector<std::pair<int, int>>{});
    const int blocks = program.spin_scheme == SpinScheme::Virtual ? 2 : 1;
    auto host = buildPairExcludeTable(blocks * program.ntypes, pairs);
    if (!host.empty()) {
      table = torch::tensor(host, torch::kInt32).to(device_);
    }
    return host;
  }

 private:
  static void configure_threads() {
    int intra, inter;
    get_env_nthreads(intra, inter);
    if (inter &&
        static_cast<std::size_t>(inter) != at::get_num_interop_threads()) {
      try {
        at::set_num_interop_threads(inter);
      } catch (const c10::Error& error) {
        // PyTorch disallows changing the pool after parallel work starts.
        std::cerr << "WARNING: " << error.what() << std::endl;
      }
    }
    if (intra) {
      at::set_num_threads(intra);
    }
  }
};

std::shared_ptr<DeepTensorBackend> load_tensor(ModelPackage& package);

}  // namespace deepmd::runtime
