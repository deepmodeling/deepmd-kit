// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Compressed DPA4C descriptor kernels, compiled once per instruction set.
//
// The file is included once per level with `DPA4C_CPU_ISA` naming the target
// namespace, and each including translation unit is compiled with that
// level's flags. It therefore carries no include guard on purpose.
//
// Structure of one evaluation
// ---------------------------
// A thread owns a contiguous range of destination nodes together with every
// edge that reduces onto them. For each node it
//
//   1. scans its edges, evaluating the radial spline, the ordered FiLM
//      amplitude and the Cartesian harmonics, and accumulating the two
//      envelope masses and degree-wise moments in its scan workspace;
//   2. normalizes the moments and writes the saved state;
//   3. contracts the invariant readout and writes the calibrated descriptor.
//
// The backward reverses the same three steps: it differentiates the readout
// from the saved state, then rescans the edges, recomputing the spline value
// and derivative from one table row, and emits one edge cotangent.
//
// Numerics
// --------
// Scans compute in float32, reading the pair seed and adding each node's
// float32 pair sum to the energy in float64.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dpa4c/infer/harmonics.h"
#include "graph/contact_clamp.h"
#include "graph_compress.h"

// Every helper an edge scan calls per edge is inlined unconditionally. The
// scans are instantiated per angular degree, mode residual and bridging
// variant, and the unit-growth budget of the inliner would otherwise move
// helpers out of line, behind a call on every edge.
#if defined(_MSC_VER)
#define DPA4C_CPU_INLINE __forceinline
#else
#define DPA4C_CPU_INLINE inline __attribute__((always_inline))
#endif

namespace deepmd_dpa4c_cpu {
namespace DPA4C_CPU_ISA {

namespace {

/// Vector width of this level, in float lanes.
///
/// Compile time on purpose: every channel loop of the kernel is a whole
/// number of blocks, so a constant lane count turns each one into a straight
/// run of vector instructions with no peel and no tail.
constexpr int kBlock = DPA4C_CPU_BLOCK;

constexpr float kSqrtTwo = 1.41421356237309504880f;
constexpr float kSqrtThree = 1.73205080756887729353f;
constexpr float kSqrtSix = 2.44948974968f;
constexpr float kInvSqrtFive = 0.44721359549995793928f;
using deepmd_dpa4c::coupling_record;
using deepmd_dpa4c::decode_triple;
using deepmd_dpa4c::kBis222Scale;
using deepmd_dpa4c::matrix_slot;
using deepmd_dpa4c::Projection;

/// Number of harmonic components of degree `l`.
constexpr int components(int degree) { return 2 * degree + 1; }

/// Number of harmonic components of degrees one through `lmax`.
constexpr int angular_components(int lmax) {
  return lmax * (lmax + 2);  // sum_{l=1..lmax} (2l + 1)
}

// === Cutoff envelope ===

/// Radial state of one edge: the envelope and the length the table reads,
/// each with its derivative with respect to the true length.
struct EdgeEnvelope {
  float chi;        ///< Envelope value.
  float chi_slope;  ///< d(chi)/d(radius) in 1/Å.
  float seen;       ///< Length the radial table reads, in Å.
  float chain;      ///< d(seen)/d(radius).
};

/// Evaluate the C³ cutoff factor and its distance derivative.
///
/// \param radius Length in Å.
/// \param rcut Outer cutoff in Å.
/// \param derivative Receives d(cutoff)/d(radius) in 1/Å.
/// \return The cutoff factor, exactly zero at and beyond the cutoff.
DPA4C_CPU_INLINE float cutoff_factor(float radius,
                                     float rcut,
                                     float* derivative) {
  if (radius >= rcut) {
    *derivative = 0.0f;
    return 0.0f;
  }
  const float inv_rcut = 1.0f / rcut;
  const float x = radius * inv_rcut;
  const float u = 1.0f - x;
  const float series = deepmd_dpa4c::cutoff_series(x);
  const float u2 = u * u;
  *derivative = inv_rcut * deepmd_dpa4c::cutoff_slope(x, u);
  return u2 * u2 * series;
}

/// Evaluate the radial state of one edge.
///
/// A plain specialization reads the table at the true length and takes the
/// cutoff factor as the envelope. A bridged specialization reads the separation
/// of the pair through its contact clamp, whose data edge \f$e\f$ and inner
/// fraction \f$a\f$ freeze it at and below \f$a e\f$: with the window
/// parameter \f$t=\mathrm{clamp}((r-a e)/((1-a)e),0,1)\f$, a bond shorter than
/// the edge is read at
/// \f$\tilde r=\tfrac{1+a}{2}e+(1-a)\,e\,S(t)\f$ with
/// \f$S(t)=7t^5-14t^6+10t^7-2.5t^8\f$, the antiderivative of the septic
/// smootherstep \f$h(t)=35t^4-84t^5+70t^6-20t^7\f$, and a longer one at its
/// true length. Both are the polynomials of the portable descriptor in the
/// same Horner forms. The radial table and the cutoff factor \f$c\f$ read
/// \f$\tilde r\f$, so the envelope is \f$c(\tilde r)\f$ and both slopes pass
/// through \f$d\tilde r/dr=h(t)\f$, which is one outside the window.
///
/// \param radius Regularized distance in Å.
/// \param edge Data edge \f$e\f$ of the pair in Å.
/// \param rcut Outer cutoff in Å.
/// \param inner Inner fraction \f$a\f$ of the contact clamp.
/// \return The envelope vanishes when the clamped distance reaches the cutoff.
template <bool BRIDGED>
DPA4C_CPU_INLINE EdgeEnvelope
envelope(float radius, float edge, float rcut, float inner) {
  EdgeEnvelope state;
  if (!BRIDGED || radius >= edge) {
    state.chi = cutoff_factor(radius, rcut, &state.chi_slope);
    state.seen = radius;
    state.chain = 1.0f;
    return state;
  }

  const float width = (1.0f - inner) * edge;
  const float t =
      std::min(std::max((radius - inner * edge) / width, 0.0f), 1.0f);
  state.seen =
      deepmd::clamp_plateau(edge, inner) + width * deepmd::clamp_rise(t);
  state.chain = deepmd::clamp_slope(t);
  float cutoff_slope = 0.0f;
  state.chi = cutoff_factor(state.seen, rcut, &cutoff_slope);
  state.chi_slope = cutoff_slope * state.chain;
  return state;
}

// === Cartesian harmonics ===

// The scalar degree is constant and omitted. The remaining components of
// degree l start at l*l - 1. Expanding the component indices at compile
// time removes the per-component switch from the edge loop.
template <int LMAX>
using HighComponents = std::make_index_sequence<angular_components(LMAX) - 8>;

template <std::size_t... I>
DPA4C_CPU_INLINE void harmonics(
    float x, float y, float z, float* basis, std::index_sequence<I...>) {
  const deepmd_dpa4c::Harmonics direction{x, y, z};
  direction.low(basis);
  ((basis[8 + I] = direction.high(I)), ...);
}

template <std::size_t... I>
DPA4C_CPU_INLINE void harmonics_backward(float x,
                                         float y,
                                         float z,
                                         const float* cotangent,
                                         float* gradient,
                                         std::index_sequence<I...>) {
  const deepmd_dpa4c::Harmonics direction{x, y, z};
  direction.low_gradient(cotangent, gradient);
  (direction.add_high_gradient(I, cotangent[8 + I], gradient), ...);
}

// === Radial spline ===

/// Six coefficient vectors per channel block, followed by one contiguous
/// sextet per mode. Both layouts use the same Horner chains. A block width
/// of one addresses the mode tail.
template <int Width, bool WithSlope>
DPA4C_CPU_INLINE void spline_value(const float* __restrict interval,
                                   float dx,
                                   int blocks,
                                   float* __restrict value,
                                   float* __restrict derivative = nullptr) {
  for (int index = 0; index < blocks; ++index) {
    const float* __restrict coefficients = interval + index * 6 * Width;
    for (int lane = 0; lane < Width; ++lane) {
      const float c5 = coefficients[5 * Width + lane];
      const float c4 = coefficients[4 * Width + lane];
      const float c3 = coefficients[3 * Width + lane];
      const float c2 = coefficients[2 * Width + lane];
      const float c1 = coefficients[Width + lane];
      const float c0 = coefficients[lane];
      float accumulator = c5;
      accumulator = accumulator * dx + c4;
      accumulator = accumulator * dx + c3;
      accumulator = accumulator * dx + c2;
      accumulator = accumulator * dx + c1;
      value[index * Width + lane] = accumulator * dx + c0;
      if constexpr (WithSlope) {
        float slope = 5.0f * c5;
        slope = slope * dx + 4.0f * c4;
        slope = slope * dx + 3.0f * c3;
        slope = slope * dx + 2.0f * c2;
        derivative[index * Width + lane] = slope * dx + c1;
      }
    }
  }
}

// === Per-edge geometry ===

/// Everything one edge contributes, resolved once per direction.
struct EdgeGeometry {
  float direction[3];
  float squared_distance;  ///< Unregularized, in Å².
  /// Descriptor-regularized length in Å.
  float radius;
  float chi;
  float chi_slope;
  /// Slope of the length the table reads with respect to the true length.
  float chain;
  int64_t interval;
  float dx;
  int64_t pair;
};

/// A bridged scan keeps zero-envelope edges for the analytical pair
/// potential and skips their descriptor terms.
enum class Contribution { None, PairOnly, Descriptor };

template <bool BRIDGED>
DPA4C_CPU_INLINE Contribution resolve_edge(const Arguments& arguments,
                                           const Layout& layout,
                                           int64_t edge,
                                           int64_t center_type,
                                           EdgeGeometry* geometry) {
  if (arguments.edge_mask != nullptr && !arguments.edge_mask[edge]) {
    return Contribution::None;
  }
  const int64_t neighbor = arguments.source[edge];
  const int64_t neighbor_type = arguments.atype[neighbor];
  if (neighbor_type >= layout.type_count - 1) {
    return Contribution::None;
  }
  const float* vector = arguments.edge_vec + 3 * edge;
  const float squared =
      vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
  const float radius = std::sqrt(squared + arguments.eps * arguments.eps);
  const float contact_edge =
      BRIDGED && arguments.contact_edges != nullptr
          ? arguments
                .contact_edges[center_type * layout.type_count + neighbor_type]
          : 0.0f;
  const EdgeEnvelope state = envelope<BRIDGED>(
      radius, contact_edge, arguments.rcut, arguments.contact_inner);
  if (!BRIDGED && state.chi == 0.0f) {
    return Contribution::None;
  }
  const float inverse = 1.0f / radius;
  geometry->direction[0] = vector[0] * inverse;
  geometry->direction[1] = vector[1] * inverse;
  geometry->direction[2] = vector[2] * inverse;
  geometry->squared_distance = squared;
  geometry->radius = radius;
  geometry->chi = state.chi;
  geometry->chi_slope = state.chi_slope;
  geometry->chain = state.chain;
  geometry->pair = center_type * layout.type_count + neighbor_type;
  if (BRIDGED && state.chi == 0.0f) {
    return Contribution::PairOnly;
  }
  const float coordinate = std::min(state.seen, arguments.table_max);
  int64_t interval = static_cast<int64_t>(coordinate / arguments.table_stride);
  interval = std::min<int64_t>(interval, layout.spline_count - 1);
  geometry->interval = interval;
  geometry->dx =
      coordinate - static_cast<float>(interval) * arguments.table_stride;
  return Contribution::Descriptor;
}

}  // namespace

#include "readout.inc"
#include "scan.inc"

namespace {

template <int LMAX, bool BRIDGED>
Kernels degree_kernels(bool has_modes) {
  return has_modes ? Kernels{kBlock, forward_scan<LMAX, true, BRIDGED>,
                             backward_scan<LMAX, true, BRIDGED>}
                   : Kernels{kBlock, forward_scan<LMAX, false, BRIDGED>,
                             backward_scan<LMAX, false, BRIDGED>};
}

template <bool BRIDGED>
Kernels bridging_kernels(int lmax, bool has_modes) {
  switch (lmax) {
    case 2:
      return degree_kernels<2, BRIDGED>(has_modes);
    case 3:
      return degree_kernels<3, BRIDGED>(has_modes);
    case 4:
      return degree_kernels<4, BRIDGED>(has_modes);
    default:
      throw std::invalid_argument("Unsupported DPA4C angular degree");
  }
}

}  // namespace

/// Return the entry points of this instruction-set level.
///
/// A bridged model is a compile-time specialization like the angular degree
/// and the mode residual: a plain descriptor must not carry the contact clamp
/// arithmetic of the edge envelope, nor the accumulator and the branch of the
/// analytical pair potential, of a bridged one.
Kernels kernels(int lmax, bool has_modes, bool bridged) {
  return bridged ? bridging_kernels<true>(lmax, has_modes)
                 : bridging_kernels<false>(lmax, has_modes);
}

}  // namespace DPA4C_CPU_ISA
}  // namespace deepmd_dpa4c_cpu
