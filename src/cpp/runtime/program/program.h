// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>
#include <deepmd/c_api.h>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace deepmd::runtime {
struct Archive;

struct EntrySource {
  std::string torch_version;
  std::string program;
  std::string operation;
  std::vector<std::string> dependencies;
};

struct MeshLimits {
  double spacing;
  int64_t order;
  int64_t channels;
};

struct WaveLimits {
  double cutoff;
  std::optional<std::array<int64_t, 3>> bounds;
};

struct FrameLimits {
  std::vector<MeshLimits> meshes;
  std::vector<WaveLimits> waves;
  int64_t min_atoms = 0;
  int64_t max_atoms = INT64_MAX;

  bool reciprocal() const { return !meshes.empty() || !waves.empty(); }
  bool restricted_size() const { return min_atoms || max_atoms < INT64_MAX; }
};

std::optional<int64_t> row_axis(const DP_Quantity& spec);
bool has_grid(const DP_EntryInfo& entry);

inline bool in_range(int64_t value, const DP_IndexRange& range) {
  return value >= range.begin && value < range.end;
}
}  // namespace deepmd::runtime

// Handles share the pinned reader and immutable descriptions. Every pointer in
// info refers to storage owned by the archive.
struct DP_Program {
  explicit DP_Program(const char* path);
  std::shared_ptr<deepmd::runtime::Archive> archive;
  const DP_EntryInfo* single_domain(const DP_EntryInfo& candidate) const;
  const deepmd::runtime::FrameLimits& limits(const DP_EntryInfo& entry) const;
  const deepmd::runtime::EntrySource& source(const DP_EntryInfo& entry) const;
  std::vector<at::Tensor> constants(const DP_EntryInfo& entry,
                                    c10::Device device) const;
  void extract(const std::string& record, const std::string& path) const;
  DP_ProgramInfo info{};
};
