// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <deepmd/deepmd.hpp>
#include <optional>
#include <string_view>
#include <vector>

#include "domain.h"
#include "exchange.h"
#include "model.h"
#include "parameter_source.h"

namespace LAMMPS_NS {
class NeighList;

void check_neighbor_coverage(LAMMPS* lmp,
                             const NeighList* list,
                             const std::vector<int>& mapping);

// The first six components define the global virial order. Centroid stress
// requires all nine, with the coordinate axis first in LAMMPS.
inline constexpr int virial_order[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};

inline std::array<double, 9> model_cell(const Domain& domain, double length) {
  const auto* h = domain.h;
  return {h[0] / length,
          0.,
          0.,
          h[5] / length,
          h[1] / length,
          0.,
          h[4] / length,
          h[3] / length,
          h[2] / length};
}

// Conditions borrow host or device storage through submission. A view with
// rank zero denotes an absent input, even on a domain with zero atomic rows.
struct FrameInputs {
  DP_View positions{}, types{}, cell{};
  DP_View first_type{}, spin{}, frame{}, atomic{}, charge{};

  deepmd::Result evaluate(Model& model,
                          const OutputRequest& request,
                          const DP_Neighbors& neighbors,
                          const DP_Partition* partition,
                          const DP_Stream* stream = nullptr) const;
};

// The row order is shared by all physical inputs and recovered on writeback.
// Local periodic images have an owner index and an integer lattice shift.
struct AtomMapping : protected Pointers {
  explicit AtomMapping(LAMMPS* lmp) : Pointers(lmp) {}
  std::vector<int> rows, slots;
  size_t owned = 0;
  BrickExchange exchange;

  void index_atoms(const std::vector<int>& types);
  void unpack(const DP_OutputView& output,
              int width,
              const void* values,
              const uint8_t* mask,
              std::vector<double>& destination,
              std::vector<uint8_t>* valid) const;
};

class HostFrame : private AtomMapping {
 public:
  explicit HostFrame(LAMMPS* lmp) : AtomMapping(lmp) {}
  int64_t prepare(NeighList* list,
                  const std::vector<int>& types,
                  double length,
                  const StepParameters& parameters);
  deepmd::Result evaluate(Model& model,
                          const OutputRequest& request,
                          const StepParameters& parameters);
  void read(const deepmd::Result& result,
            const char* name,
            int width,
            std::vector<double>& destination,
            std::vector<uint8_t>* valid = nullptr) const;

 private:
  std::vector<int64_t> types, offsets, sources, images, ids;
  std::vector<double> positions, spin, atomic;
  std::vector<float> positions32, spin32, atomic32, frame32;
  std::array<double, 9> cell;
  double length;
  double candidate_radius = 0.;
  NeighList* neighbors;
  void candidates(double radius);
};

struct HostOutput {
  std::vector<double> energy, force, magnetic, virial, atom_energy, atom_virial;
  std::vector<uint8_t> magnetic_valid;
};

}  // namespace LAMMPS_NS
