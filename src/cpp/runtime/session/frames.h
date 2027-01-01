// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include "runtime/validation/layout.h"

struct DP_Session;

namespace deepmd::runtime {

struct AtomSlots;

struct Arrays {
  c10::Device device;
  std::vector<Span> spans;
  Shortage shortage{};

  at::Tensor read(const DP_View& input, const char* name, bool host = false);

  at::Tensor write(const DP_Buffer* buffer,
                   const char* name,
                   int32_t dtype,
                   at::IntArrayRef shape);
};

// Complete frames retain independent atom and point boundaries until a
// rectangular slice is passed to the runner. External neighbor rows
// use row_map to translate absolute source slots to padded indices.
struct Batch {
  int64_t frames = 0;
  int64_t atoms = 0;
  int64_t points = 0;
  at::Tensor point_offsets;
  at::Tensor slot_offsets;
  at::Tensor row_map;

  Batch() = default;
  Batch(Arrays& arrays,
        const DP_Call& call,
        const DP_EntryInfo& entry,
        const at::Tensor& positions);

  bool grouped() const {
    return point_offsets.defined() ||
           (slot_offsets.defined() && !row_map.defined());
  }

  int64_t begin(int64_t frame) const;
  const at::Tensor& offsets(const DP_Quantity& quantity, int64_t axis) const;

  at::Tensor padded(const at::Tensor& value, int64_t fill) const;

  std::vector<int64_t> shape(const DP_Quantity& quantity) const;
};

struct Inputs {
  Batch batch;
  std::vector<at::Tensor> arguments;

  Inputs() = default;
  Inputs(Arrays& arrays,
         const DP_Session& session,
         const DP_Call& call,
         at::Tensor positions);

  Inputs group(const DP_Session& session, int64_t first) const;

 private:
  void prepare(const DP_Session& session, AtomSlots& slots);
};

}  // namespace deepmd::runtime
