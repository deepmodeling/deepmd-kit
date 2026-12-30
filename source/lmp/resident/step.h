// SPDX-FileCopyrightText: 2026 The DeePMD-kit contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef DP_LMP_RESIDENT_STEP_H
#define DP_LMP_RESIDENT_STEP_H

#include <cstdint>
#include <functional>

#include "verlet_kokkos.h"

// Build the same pair source against unmodified LAMMPS too.
#if defined(LMP_KOKKOS_STEP_DRIVER) && LMP_KOKKOS_STEP_DRIVER == 2 && \
    defined(KOKKOS_ENABLE_CUDA) && defined(DP_USE_CXX_API) &&         \
    defined(LMPPLUGIN) && !defined(MPI_STUBS) && MPI_VERSION >= 3 &&  \
    defined(LMP_KOKKOS_DOUBLE_DOUBLE) && defined(LMP_KOKKOS_LAYOUT_LEGACY)
#define DP_KOKKOS_GRAPH_VIEW

#if __has_include("kokkos_motion.h")
#include "kokkos_motion.h"
#endif

namespace LAMMPS_NS {

static_assert(PairKokkosStep::version == LMP_KOKKOS_STEP_DRIVER);

namespace deepmd_resident {
class ResidentLayout;
#if defined(LMP_KOKKOS_NH_BOUNDARY) && LMP_KOKKOS_STEP_BATCH >= 2
void image_tensor(void*, const double*, const double*, int, double*, double);
#endif
}  // namespace deepmd_resident

// Borrowed until the next native pair call. A generation change invalidates
// the captured parameters.
struct ResidentSpec {
  void *graph = nullptr, *force_graph = nullptr;
  std::uint64_t generation{};
  bool needs_reverse{}, prunable_ghosts{};
  // A rejected force evaluation is followed by a complete native rebuild.
  bool trial{};
  void* completion = nullptr;
};

class PairKokkosResident : public PairKokkosStep {
 public:
  std::unique_ptr<Driver> make_step_driver(LAMMPS*) final;
  virtual bool resident_capable() const = 0;
  virtual void resident_enable(bool) = 0;
  virtual bool resident_graph(ResidentSpec&) const = 0;
  std::function<bool(int, int)> reverse_rebuilt;

 protected:
  ~PairKokkosResident() = default;

 private:
  // Reuse transport allocations between runs, never an old atom mapping.
  std::shared_ptr<deepmd_resident::ResidentLayout> layout_;
};
}  // namespace LAMMPS_NS
#endif
#endif
