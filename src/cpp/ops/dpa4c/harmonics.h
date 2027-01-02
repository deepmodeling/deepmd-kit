// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd_dpa4c {

#if defined(__CUDACC__)
#define DPA4C_HARMONIC __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define DPA4C_HARMONIC __forceinline
#else
#define DPA4C_HARMONIC inline __attribute__((always_inline))
#endif

/// Real solid harmonics of a regularized direction u = r / sqrt(r² + eps²).
/// Each polynomial is homogeneous in u. Substituting one for its squared
/// norm changes both values and coordinate derivatives at short distances.
struct Harmonics {
  float x, y, z;
  static constexpr float sqrt_three = 1.7320508075688772935f;

  /// Degrees one and two in increasing component order.
  DPA4C_HARMONIC void low(float* basis) const {
    basis[0] = x;
    basis[1] = y;
    basis[2] = z;
    basis[3] = sqrt_three * x * y;
    basis[4] = sqrt_three * y * z;
    basis[5] = z * z - 0.5f * (x * x + y * y);
    basis[6] = sqrt_three * x * z;
    basis[7] = 0.5f * sqrt_three * (x * x - y * y);
  }

  DPA4C_HARMONIC void low_gradient(const float* g, float* du) const {
    du[0] = g[0] + sqrt_three * (g[3] * y + g[6] * z + g[7] * x) - g[5] * x;
    du[1] = g[1] + sqrt_three * (g[3] * x + g[4] * z - g[7] * y) - g[5] * y;
    du[2] = g[2] + sqrt_three * (g[4] * y + g[6] * x) + 2.0f * g[5] * z;
  }

  /// Transform direction and radius derivatives into a Cartesian gradient.
  /// For u = v / r, r² = v·v + eps², the angular term is (I - u uᵀ) du / r.
  /// The double cross product keeps it transverse when du is nearly radial.
  /// The remaining (eps / r)² du term accounts for the regularized length.
  DPA4C_HARMONIC void edge_gradient(const float* du,
                                    float radial,
                                    float inverse_radius,
                                    float eps,
                                    float* output) const {
    const float tx = y * du[2] - z * du[1];
    const float ty = z * du[0] - x * du[2];
    const float tz = x * du[1] - y * du[0];
    const float ratio = eps * inverse_radius;
    const float correction = ratio * ratio;
    output[0] =
        (ty * z - tz * y + correction * du[0]) * inverse_radius + radial * x;
    output[1] =
        (tz * x - tx * z + correction * du[1]) * inverse_radius + radial * y;
    output[2] =
        (tx * y - ty * x + correction * du[2]) * inverse_radius + radial * z;
  }

  /// Degree three occupies indices 0 through 6, degree four 7 through 15.
  /// The scan selects each component at compile time.
  DPA4C_HARMONIC float high(int index) const {
    const float z2 = z * z;
    const float xy2 = x * x + y * y;
    const float difference = x * x - y * y;
    switch (index) {
      case 0:
        return 0.79056941504209483f * y * (3.0f * x * x - y * y);
      case 1:
        return 3.87298334620741689f * x * y * z;
      case 2:
        return 0.61237243569579452f * y * (4.0f * z2 - xy2);
      case 3:
        return 0.5f * z * (2.0f * z2 - 3.0f * xy2);
      case 4:
        return 0.61237243569579452f * x * (4.0f * z2 - xy2);
      case 5:
        return 1.93649167310370844f * z * difference;
      case 6:
        return 0.79056941504209483f * x * (x * x - 3.0f * y * y);
      case 7:
        return 2.95803989154980802f * x * y * difference;
      case 8:
        return 2.09165006633518887f * y * z * (3.0f * x * x - y * y);
      case 9:
        return 1.11803398874989485f * x * y * (6.0f * z2 - xy2);
      case 10:
        return 0.79056941504209483f * y * z * (4.0f * z2 - 3.0f * xy2);
      case 11:
        return z2 * (z2 - 3.0f * xy2) + 0.375f * xy2 * xy2;
      case 12:
        return 0.79056941504209483f * x * z * (4.0f * z2 - 3.0f * xy2);
      case 13:
        return 0.55901699437494742f * difference * (6.0f * z2 - xy2);
      case 14:
        return 2.09165006633518887f * x * z * (x * x - 3.0f * y * y);
      default:
        return 0.73950997288745200f *
               (x * x * x * x - 6.0f * x * x * y * y + y * y * y * y);
    }
  }

  /// Add the direction derivative of one weighted high-degree component.
  DPA4C_HARMONIC void add_high_gradient(int index,
                                        float weight,
                                        float* du) const {
    const float z2 = z * z;
    const float xy2 = x * x + y * y;
    const float difference = x * x - y * y;
    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;
    switch (index) {
      case 0: {
        constexpr float k = 0.79056941504209483f;
        dx = 6.0f * k * x * y;
        dy = 3.0f * k * difference;
        break;
      }
      case 1: {
        constexpr float k = 3.87298334620741689f;
        dx = k * y * z;
        dy = k * x * z;
        dz = k * x * y;
        break;
      }
      case 2: {
        constexpr float k = 0.61237243569579452f;
        dx = -2.0f * k * x * y;
        dy = k * (4.0f * z2 - xy2 - 2.0f * y * y);
        dz = 8.0f * k * y * z;
        break;
      }
      case 3: {
        dx = -3.0f * x * z;
        dy = -3.0f * y * z;
        dz = 3.0f * z2 - 1.5f * xy2;
        break;
      }
      case 4: {
        constexpr float k = 0.61237243569579452f;
        dx = k * (4.0f * z2 - xy2 - 2.0f * x * x);
        dy = -2.0f * k * x * y;
        dz = 8.0f * k * x * z;
        break;
      }
      case 5: {
        constexpr float k = 1.93649167310370844f;
        dx = 2.0f * k * x * z;
        dy = -2.0f * k * y * z;
        dz = k * difference;
        break;
      }
      case 6: {
        constexpr float k = 0.79056941504209483f;
        dx = 3.0f * k * difference;
        dy = -6.0f * k * x * y;
        break;
      }
      case 7: {
        constexpr float k = 2.95803989154980802f;
        dx = k * y * (3.0f * x * x - y * y);
        dy = k * x * (x * x - 3.0f * y * y);
        break;
      }
      case 8: {
        constexpr float k = 2.09165006633518887f;
        dx = 6.0f * k * x * y * z;
        dy = 3.0f * k * z * difference;
        dz = k * y * (3.0f * x * x - y * y);
        break;
      }
      case 9: {
        constexpr float k = 1.11803398874989485f;
        dx = k * y * (6.0f * z2 - xy2 - 2.0f * x * x);
        dy = k * x * (6.0f * z2 - xy2 - 2.0f * y * y);
        dz = 12.0f * k * x * y * z;
        break;
      }
      case 10: {
        constexpr float k = 0.79056941504209483f;
        dx = -6.0f * k * x * y * z;
        dy = k * z * (4.0f * z2 - 3.0f * xy2 - 6.0f * y * y);
        dz = k * y * (12.0f * z2 - 3.0f * xy2);
        break;
      }
      case 11: {
        dx = x * (1.5f * xy2 - 6.0f * z2);
        dy = y * (1.5f * xy2 - 6.0f * z2);
        dz = z * (4.0f * z2 - 6.0f * xy2);
        break;
      }
      case 12: {
        constexpr float k = 0.79056941504209483f;
        dx = k * z * (4.0f * z2 - 3.0f * xy2 - 6.0f * x * x);
        dy = -6.0f * k * x * y * z;
        dz = k * x * (12.0f * z2 - 3.0f * xy2);
        break;
      }
      case 13: {
        constexpr float k = 0.55901699437494742f;
        dx = 2.0f * k * x * (6.0f * z2 - 2.0f * x * x);
        dy = -2.0f * k * y * (6.0f * z2 - 2.0f * y * y);
        dz = 12.0f * k * difference * z;
        break;
      }
      case 14: {
        constexpr float k = 2.09165006633518887f;
        dx = 3.0f * k * z * difference;
        dy = -6.0f * k * x * y * z;
        dz = k * x * (x * x - 3.0f * y * y);
        break;
      }
      default: {
        constexpr float k = 0.73950997288745200f;
        dx = 4.0f * k * x * (x * x - 3.0f * y * y);
        dy = -4.0f * k * y * (3.0f * x * x - y * y);
        break;
      }
    }
    du[0] += weight * dx;
    du[1] += weight * dy;
    du[2] += weight * dz;
  }
};

#undef DPA4C_HARMONIC

}  // namespace deepmd_dpa4c
