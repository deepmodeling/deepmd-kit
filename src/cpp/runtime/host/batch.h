// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "atomic_outputs.h"
#include "common.h"
#include "errors.h"
#include "graph/tensors.h"

namespace deepmd::runtime {

// A single frame and a batch write to the same set of optional outputs.
template <typename T>
struct FrameResults {
  std::vector<ENERGYTYPE>& energy;
  std::vector<T>& force;
  std::vector<T>& virial;
  AtomicOutputs<T> atomic;
  std::vector<T>* magnetic = nullptr;

  // A batch appends each frame to empty vectors. A single frame overwrites
  // each field directly, so reserving its storage preserves existing values.
  void prepare(std::size_t atoms, int frames = 1) const {
    const auto reserve = [frames](auto* field, std::size_t width) {
      if (field) {
        if (frames > 1) {
          field->clear();
        }
        field->reserve(frames * width);
      }
    };
    reserve(&energy, 1);
    reserve(&force, 3 * atoms);
    reserve(&virial, 9);
    reserve(magnetic, 3 * atoms);
    reserve(atomic.energy, atoms);
    reserve(atomic.virial, 9 * atoms);
  }
};

// The graph ABI reports one row per node. A folded graph already includes
// the image forces in its local rows. A distributed graph returns all ghost
// rows for reverse communication, but only its owned energies contribute.
struct FrameOutputs {
  const EnergyOutputs& values;
  std::int64_t owned;
  std::int64_t nodes;
  bool reduce_owned = false;

  // Rows follow the retained input order. Only external graphs can return
  // distinct ghost rows for reverse communication.
  struct Rows {
    const std::vector<int>& indices;
    std::size_t size;
  };

  // An empty partition or a frame containing only padding has no model rows.
  template <typename T>
  static void zero(std::size_t size, FrameResults<T> output) {
    auto& [energy, force, virial, atomic, magnetic] = output;
    energy.assign(1, 0);
    force.assign(size * 3, T{});
    virial.assign(9, T{});
    if (magnetic) {
      magnetic->assign(size * 3, T{});
    }
    if (atomic.energy) {
      atomic.energy->assign(size, T{});
    }
    if (atomic.virial) {
      atomic.virial->assign(size * 9, T{});
    }
  }

  template <typename T>
  void copy(const Rows& rows, FrameResults<T> output) const {
    auto& [energy, force, virial, atomic, magnetic] = output;
    if (reduce_owned) {
      copy_field(energy,
                 values.atom_energy.narrow(0, 0, owned).sum(at::kDouble));
    } else {
      copy_field(energy, values.energy);
    }
    copy_field(virial, values.virial);
    copy_rows<3>("force", rows, force, values.force, nodes);
    if (magnetic) {
      copy_rows<3>("force_mag", rows, *magnetic, values.force_mag, nodes);
    }
    if (atomic.energy) {
      copy_rows<1>("atom_energy", rows, *atomic.energy,
                   values.atom_energy.narrow(0, 0, owned), owned);
    }
    if (atomic.virial) {
      copy_rows<9>("atom_virial", rows, *atomic.virial, values.atom_virial,
                   nodes);
    }
  }

  template <typename T>
  static void copy_field(std::vector<T>& out, const at::Tensor& field) {
    const auto cpu =
        field.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
    const T* data = cpu.template data_ptr<T>();
    out.assign(data, data + cpu.numel());
  }

  template <int Width, typename T>
  static void copy_rows(const char* name,
                        const Rows& rows,
                        std::vector<T>& out,
                        const at::Tensor& field,
                        std::int64_t expected) {
    const auto count = static_cast<std::size_t>(expected);
    if (count > rows.indices.size() || field.dim() == 0 ||
        field.size(0) != expected || field.numel() != expected * Width) {
      throw deepmd_exception(std::string(name) +
                             " does not match the output row map.");
    }
    if (!count) {
      out.assign(rows.size * Width, T{});
      return;
    }
    const auto cpu =
        field.to(at::kCPU, c10::CppTypeToScalarType<T>::value).contiguous();
    const T* src = cpu.template data_ptr<T>();
    if (count == rows.size) {
      out.assign(src, src + cpu.numel());
      return;
    }
    out.assign(rows.size * Width, T{});
    for (std::size_t i = 0; i < count; ++i) {
      const auto dest = static_cast<std::size_t>(rows.indices[i]) * Width;
      std::copy_n(src + i * Width, Width, out.data() + dest);
    }
  }
};

// Standalone calls supply one type array shared by all coordinate frames.
template <typename VALUETYPE>
int frame_count(const std::vector<VALUETYPE>& coord,
                const std::size_t atom_count) {
  if (atom_count == 0) {
    throw deepmd::deepmd_exception(
        "standalone inference requires at least one atom");
  }
  const std::size_t stride = atom_count * 3;
  if (coord.size() % stride != 0 || coord.empty()) {
    throw deepmd::deepmd_exception("coord has " + std::to_string(coord.size()) +
                                   " values. Expected a positive multiple of " +
                                   std::to_string(stride) + " for " +
                                   std::to_string(atom_count) + " atoms.");
  }
  if (coord.size() / stride > std::numeric_limits<int>::max()) {
    throw deepmd_exception("Frame count exceeds the supported range.");
  }
  return static_cast<int>(coord.size() / stride);
}

// A shared field keeps its original storage. A per-frame field reuses a
// single contiguous block for the duration of each synchronous evaluation.
template <typename T>
class FrameField {
 public:
  FrameField(const std::vector<T>& values,
             int nframes,
             std::size_t stride,
             const char* name,
             bool broadcast = false)
      : values_(values), stride_(stride) {
    const auto expected = static_cast<std::size_t>(nframes) * stride;
    if (!values.empty() && values.size() != expected &&
        !(broadcast && values.size() == stride)) {
      const auto shared =
          broadcast ? std::to_string(stride) + " shared values or " : "";
      throw deepmd_exception(
          std::string(name) + " has " + std::to_string(values.size()) +
          " values. Expected " + shared + std::to_string(expected) +
          " values for " + std::to_string(nframes) + " frames.");
    }
  }

  const std::vector<T>& read(int frame) {
    if (values_.size() <= stride_) {
      return values_;
    }
    const auto first = values_.begin() + frame * stride_;
    block_.assign(first, first + stride_);
    return block_;
  }

 private:
  const std::vector<T>& values_;
  std::size_t stride_;
  std::vector<T> block_;
};

// A standalone batch and each of its frames have the same input fields.
// Only mixed-type batches supply separate type arrays for each frame.
template <typename T>
struct FrameInputs {
  const std::vector<T>& coord;
  const std::vector<int>& atype;
  const std::vector<T>& box;
  const std::vector<T>& fparam;
  const std::vector<T>& aparam;
  const std::vector<double>& charge_spin;
  const std::vector<T>& spin;
};

// Each frame builds its own image list. Reuse the output buffers after
// appending the folded local rows to their respective batch arrays.
template <typename T, typename Model, typename Evaluate>
void compute_frames(const Model& model,
                    int nframes,
                    const FrameInputs<T>& inputs,
                    FrameResults<T> output,
                    Evaluate evaluate) {
  if (nframes == 1) {
    evaluate(output, inputs);
    return;
  }
  auto& [energy, force, virial, atomic, magnetic] = output;
  const auto atoms =
      inputs.coord.size() / (3 * static_cast<std::size_t>(nframes));
  FrameField<T> xyz(inputs.coord, nframes, 3 * atoms, "coord");
  FrameField<int> types(inputs.atype, nframes, atoms, "atype", true);
  FrameField<T> cells(inputs.box, nframes, 9, "box");
  FrameField<T> frames(inputs.fparam, nframes, model.dim_fparam(), "fparam",
                       true);
  FrameField<T> sites(inputs.aparam, nframes, atoms * model.dim_aparam(),
                      "aparam", true);
  FrameField<double> states(inputs.charge_spin, nframes, model.dim_chg_spin(),
                            "charge_spin", true);
  FrameField<T> spins(inputs.spin, nframes, 3 * atoms, "spin");

  output.prepare(atoms, nframes);
  std::vector<ENERGYTYPE> frame_energy;
  std::vector<T> frame_force, frame_virial, frame_magnetic;
  std::vector<T> atom_energy, atom_virial;
  FrameResults<T> frame{frame_energy,
                        frame_force,
                        frame_virial,
                        {atomic.energy ? &atom_energy : nullptr,
                         atomic.virial ? &atom_virial : nullptr},
                        magnetic ? &frame_magnetic : nullptr};

  const auto append = [](auto& batch, const auto& field) {
    batch.insert(batch.end(), field.begin(), field.end());
  };
  for (int i = 0; i < nframes; ++i) {
    const FrameInputs<T> block{xyz.read(i),    types.read(i), cells.read(i),
                               frames.read(i), sites.read(i), states.read(i),
                               spins.read(i)};
    evaluate(frame, block);
    append(energy, frame.energy);
    append(force, frame.force);
    append(virial, frame.virial);
    if (magnetic) {
      append(*magnetic, frame_magnetic);
    }
    if (atomic.energy) {
      append(*atomic.energy, atom_energy);
    }
    if (atomic.virial) {
      append(*atomic.virial, atom_virial);
    }
  }
}

}  // namespace deepmd::runtime
