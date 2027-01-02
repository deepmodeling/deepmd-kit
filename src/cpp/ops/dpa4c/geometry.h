// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>

namespace deepmd_dpa4c {

constexpr int kMaxDegree = 4;
constexpr int kMaxChannels = 128;
constexpr int kMaxRadialModes = 8;

constexpr int triangular(int width) { return width * (width + 1) / 2; }

constexpr int degree_one_width(int channels) {
  int exponent = 0;
  for (int value = channels; value > 1; value >>= 1) {
    ++exponent;
  }
  const int width = 1 << ((exponent + 1) / 2);
  return width < 4 ? 4 : width;
}

constexpr int degree_two_width(int channels) {
  const int width = degree_one_width(channels) >> 1;
  return width < 4 ? 4 : width;
}

constexpr int degree_rank(int degree, int rank_one, int rank_two) {
  return degree == 1 ? rank_one : (degree == 2 ? rank_two : 1);
}

// Independent probe contractions emitted by one degree triple. Axes carrying
// equal degrees are symmetric under the symmetrized coupling, so only one
// representative of each orbit is emitted.
constexpr int triple_outputs(int l1, int l2, int l3, int k1, int k2) {
  const int r1 = degree_rank(l1, k1, k2);
  const int r2 = degree_rank(l2, k1, k2);
  const int r3 = degree_rank(l3, k1, k2);
  if (l1 == l3) {
    return r1 * (r1 + 1) * (r1 + 2) / 6;
  }
  if (l1 == l2) {
    return triangular(r1) * r3;
  }
  if (l2 == l3) {
    return r1 * triangular(r2);
  }
  return r1 * r2 * r3;
}

/// Coordinates shared by CPU and CUDA compression artifacts. Spin invariants
/// occupy the interval immediately before the two normalization divisors.
struct GeometryLayout {
  int channels;
  int lmax;
  int degree_channels[kMaxDegree + 1]{};
  int ranks[kMaxDegree]{};
  int moment_width = 0;
  int gram_base;
  int bispectrum_base;
  int closed_222_base = 0;
  int coupling_count = 0;
  int quartic_base = 0;
  int divisor_base = 0;
  int type_base = 0;
  int output_width = 0;

  constexpr int degree_offset(int degree) const {
    int offset = 0;
    for (int lower = 0; lower < degree; ++lower) {
      offset += (2 * lower + 1) * degree_channels[lower];
    }
    return offset;
  }

  constexpr GeometryLayout(int width, int degree)
      : channels(width),
        lmax(degree),
        gram_base(width),
        bispectrum_base(width) {
    degree_channels[0] = width;
    degree_channels[1] = degree_one_width(width);
    degree_channels[2] = degree_two_width(width);
    for (int l = 1; l <= lmax; ++l) {
      if (l > 2) {
        degree_channels[l] = 1;
      }
      ranks[l - 1] = degree_rank(l, degree_channels[2], 2);
      bispectrum_base += triangular(degree_channels[l]);
    }
    moment_width = degree_offset(lmax + 1);

    // Sorted, parity-even degree triples in artifact order. The 112 and
    // 222 contractions are closed forms and have no sparse record.
    quartic_base = bispectrum_base;
    for (int a = 1; a <= lmax; ++a) {
      for (int b = a; b <= lmax; ++b) {
        for (int c = b; c <= lmax && c <= a + b; ++c) {
          if ((a + b + c) % 2 != 0) {
            continue;
          }
          if (a == 2 && c == 2) {
            closed_222_base = quartic_base;
          } else if (!(a == 1 && b == 1 && c == 2)) {
            ++coupling_count;
          }
          quartic_base += triple_outputs(a, b, c, ranks[0], ranks[1]);
        }
      }
    }
    divisor_base = quartic_base + ranks[0] * ranks[1];
    type_base = divisor_base + 2;
    output_width = type_base + width;
  }
};

// Signed unit-Frobenius normalization -sqrt(12/35) of the Cartesian 222
// coupling. For symmetric tensors tr(ABC) = tr(CBA) = tr(ACB).
constexpr float kBis222Scale = -0.58554004376911988f;

#ifdef __CUDACC__
#define DPA4C_INLINE __host__ __device__ __forceinline__
#else
#define DPA4C_INLINE inline
#endif

DPA4C_INLINE float cutoff_series(float x) {
  return 1.0f + x * (4.0f + x * (10.0f + x * (20.0f + 35.0f * x)));
}

/// Derivative with respect to fractional radius x, with u = 1 - x.
/// Factoring the polynomial avoids cancellation at the interval ends.
DPA4C_INLINE float cutoff_slope(float x, float u) {
  const float x2 = x * x;
  return -280.0f * x2 * x2 * u * u * u;
}

enum class Projection { Alignment, Probe };
constexpr int kReadoutMatrices = 8;

// Each degree stores its matrix followed by its transpose, padded to C1.
DPA4C_INLINE constexpr int matrix_slot(Projection kind,
                                       int degree,
                                       bool transpose = false) {
  return (kind == Projection::Probe ? 4 : 0) + 2 * (degree - 1) + transpose;
}

constexpr int kCouplingFields = 8;

struct CouplingRecord {
  int degrees[3];
  int nonzero_begin;
  int nonzero_count;
  int probe_begin;
  int probe_count;
  int coordinate;
};

DPA4C_INLINE CouplingRecord coupling_record(const int32_t* records, int index) {
  const int32_t* row = records + index * kCouplingFields;
  return {{row[0], row[1], row[2]}, row[3], row[4], row[5], row[6], row[7]};
}

/// Three unsigned byte indices, used for both probes and harmonic components.
struct Triple {
  int index[3];
};

DPA4C_INLINE Triple decode_triple(int32_t packed) {
  return {{packed & 0xff, (packed >> 8) & 0xff, (packed >> 16) & 0xff}};
}

#undef DPA4C_INLINE

}  // namespace deepmd_dpa4c
