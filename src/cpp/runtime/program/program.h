// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <deepmd/c_api.h>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace deepmd::runtime {
struct Archive;

struct FrameLimits {
  int64_t min_atoms = 0;
  int64_t max_atoms = INT64_MAX;
};

std::optional<int64_t> row_axis(const DP_Quantity& spec);

inline bool in_range(int64_t value, const DP_IndexRange& range) {
  return value >= range.begin && value < range.end;
}
}  // namespace deepmd::runtime

// Handles share the pinned reader and immutable descriptions. Every pointer in
// info refers to storage owned by the archive.
struct DP_Program {
  explicit DP_Program(const char* path);
  std::shared_ptr<deepmd::runtime::Archive> archive;
  const deepmd::runtime::FrameLimits& limits(const DP_EntryInfo& entry) const;
  DP_ProgramInfo info{};
};

namespace deepmd::runtime {

using Tensors = std::vector<at::Tensor>;

enum class Capture { None, Fixed, Candidates };

struct Runner {
  std::function<Tensors(const Tensors&, void*)> compute;
  Capture capture = Capture::None;

  bool captures_positions(const at::Tensor& positions) const {
    return capture != Capture::None && positions.is_cuda();
  }

  Tensors run(const Tensors& arguments, void* stream) const;
};

Runner bind(const DP_Program& program,
            const DP_EntryInfo& entry,
            int device_index);

}  // namespace deepmd::runtime
