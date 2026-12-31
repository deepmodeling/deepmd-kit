// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Destination-local edge scans of the compressed DPA4C descriptor.
//
// One thread owns every edge of a destination row. Channel blocks form
// the vector axis within each angular component.

namespace {

/// Flat index of harmonic component `m` of degree `l`.
constexpr int angular_slot(int degree, int component) {
  return degree * degree - 1 + component;
}

/// Four partial sums shorten the dependency chain. Both orientations of
/// the angular matrix use a whole number of ISA blocks per row.
constexpr int kWays = 4;
constexpr int padded_width(int size) {
  return (size + kBlock - 1) / kBlock * kBlock;
}
constexpr int kPartialWidth =
    padded_width(std::max(kMaxWidth, angular_components(kMaxDegree)));

/// Per-thread buffers for one node range in a cache-line-aligned arena.
class ScanWorkspace {
 public:
  ScanWorkspace(const Layout& layout, int angular_pad, int slot_pad = 0) {
    const bool backward = slot_pad != 0;
    const int channels = layout.padded_channels;
    const int slots = angular_components(layout.lmax);
    struct Buffer {
      float** target;
      int count;
    };
    const Buffer buffers[] = {
        {&value, channels},
        {&amplitude, channels},
        {&scalar, channels},
        {&angular, slots * angular_pad},
        {&moments, layout.moment_width},
        {&mixed, (backward ? 2 : 1) * layout.modes},
        {&slope, backward ? channels : 0},
        {&cotangent, backward ? channels : 0},
        {&combined, backward ? angular_pad : 0},
        {&projection, slot_pad},
        {&transposed, angular_pad * slot_pad},
        {&calibrated, backward ? layout.output_width : 0}};
    size_t total = 0;
    for (const auto& buffer : buffers) {
      total += round_up(buffer.count);
    }
    arena_.resize(total);
    float* cursor = arena_.data();
    for (const auto& buffer : buffers) {
      *buffer.target = cursor;
      cursor += round_up(buffer.count);
    }
  }

  float* value;       ///< Spline values, padded channels.
  float* slope;       ///< Spline distance derivatives.
  float* amplitude;   ///< Ordered FiLM amplitude before the envelope.
  float* cotangent;   ///< Amplitude cotangent, backward only.
  float* scalar;      ///< Degree-zero accumulator or cotangent.
  float* combined;    ///< Basis-weighted angular cotangent sum.
  float* projection;  ///< Amplitude-weighted angular cotangent sum.
  float* angular;     ///< Angular accumulators or cotangents, component major.
  float* transposed;  ///< The same, channel major, backward only.
  float* moments;     ///< Packed normalized moments.
  float* mixed;       ///< Mode values and their derivatives.
  float* calibrated;  ///< Cotangent of the uncalibrated readout.
  ReadoutWorkspace readout;

 private:
  static constexpr size_t kAlignment = 64;

  static size_t round_up(size_t count) {
    const size_t lanes = kAlignment / sizeof(float);
    return (count + lanes - 1) / lanes * lanes;
  }

  AlignedFloats arena_;
};

/// Contract rows in groups of four, adding any tail after pairwise reduction.
DPA4C_CPU_INLINE void contract_rows(const float* __restrict rows,
                                    int count,
                                    int width,
                                    const float* __restrict weights,
                                    float* __restrict output) {
  float partial[kWays][kPartialWidth];
  for (auto& sum : partial) {
    std::fill(sum, sum + width, 0.0f);
  }
  int row = 0;
  for (; row + kWays <= count; row += kWays) {
    for (int way = 0; way < kWays; ++way) {
      const float* line = rows + (row + way) * width;
      const float weight = weights[row + way];
      for (int base = 0; base < width; base += kBlock) {
        for (int lane = 0; lane < kBlock; ++lane) {
          partial[way][base + lane] += weight * line[base + lane];
        }
      }
    }
  }
  for (int column = 0; column < width; ++column) {
    output[column] = (partial[0][column] + partial[1][column]) +
                     (partial[2][column] + partial[3][column]);
  }
  for (; row < count; ++row) {
    const float* line = rows + row * width;
    for (int column = 0; column < width; ++column) {
      output[column] += weights[row] * line[column];
    }
  }
}

/// Resolve the payload slot of one CSR entry.
DPA4C_CPU_INLINE int64_t payload_slot(const Arguments& arguments,
                                      int64_t entry) {
  return arguments.destination_order == nullptr ? entry
                                                : arguments.destination_order[entry];
}

/// Evaluate the ordered FiLM amplitude of one edge over the padded channels.
///
/// Each mode broadcasts one weight across contiguous channel blocks.
/// Keeping channels innermost lets the compiler vectorize a fixed-width loop.
template <bool HAS_MODES>
DPA4C_CPU_INLINE void film_amplitude(const Arguments& arguments,
                                     const Layout& layout,
                                     int64_t pair,
                                     const float* __restrict value,
                                     const float* __restrict modes,
                                     float* __restrict amplitude) {
  const int padded = layout.padded_channels;
  const float* __restrict scale = arguments.tables->film.data() + pair * 2 * padded;
  const float* __restrict shift = scale + padded;
  for (int base = 0; base < padded; base += kBlock) {
    for (int lane = 0; lane < kBlock; ++lane) {
      amplitude[base + lane] =
          value[base + lane] * scale[base + lane] + shift[base + lane];
    }
  }
  if (HAS_MODES) {
    const float* __restrict mixing =
        arguments.tables->mixing.data() + pair * layout.modes * padded;
    for (int mode = 0; mode < layout.modes; ++mode) {
      const float weight = modes[mode];
      const float* __restrict line = mixing + mode * padded;
      for (int base = 0; base < padded; base += kBlock) {
        for (int lane = 0; lane < kBlock; ++lane) {
          amplitude[base + lane] += weight * line[base + lane];
        }
      }
    }
  }
}

/// Accumulate every degree-wise moment of one node range.
template <int LMAX, bool HAS_MODES, bool BRIDGED>
void forward_scan(const Arguments& arguments,
                  const Layout& layout,
                  int64_t node_begin,
                  int64_t node_end) {
  const int padded = layout.padded_channels;
  const int angular_pad = padded_width(layout.degree_channels[1]);
  const int slots = angular_components(LMAX);
  ScanWorkspace work(layout, angular_pad);
  float basis[angular_components(kMaxDegree)];

  for (int64_t node = node_begin; node < node_end; ++node) {
    std::fill(work.scalar, work.scalar + padded, 0.0f);
    std::fill(work.angular, work.angular + slots * angular_pad, 0.0f);
    float scalar_mass = 0.0f;
    float angular_mass = 0.0f;
    const int64_t center_type = arguments.atype[node];

    if (center_type < layout.type_count - 1) {
      for (int64_t entry = arguments.row_ptr[node];
           entry < arguments.row_ptr[node + 1]; ++entry) {
        const int64_t edge = payload_slot(arguments, entry);
        EdgeGeometry geometry;
        if (resolve_edge<BRIDGED>(arguments, layout, edge, center_type,
                                  &geometry) != Contribution::Descriptor) {
          continue;
        }
        const float* interval =
            arguments.tables->spline.data() + geometry.interval * layout.spline_stride;
        spline_value<kBlock, false>(interval, geometry.dx, layout.channel_blocks,
                                    work.value);
        if (HAS_MODES) {
          spline_value<1, false>(interval + layout.mode_offset, geometry.dx,
                                 layout.modes, work.mixed);
        }
        film_amplitude<HAS_MODES>(arguments, layout, geometry.pair,
                                  work.value, work.mixed,
                                  work.amplitude);

        const float chi = geometry.chi;
        const float chi_squared = chi * chi;
        scalar_mass += chi_squared;
        angular_mass += chi_squared * chi_squared;
        float* __restrict scalar = work.scalar;
        const float* __restrict amplitude = work.amplitude;
        for (int base = 0; base < padded; base += kBlock) {
          for (int lane = 0; lane < kBlock; ++lane) {
            scalar[base + lane] += chi * amplitude[base + lane];
          }
        }
        harmonics(geometry.direction[0], geometry.direction[1],
                        geometry.direction[2], basis, HighComponents<LMAX>{});
        for (int slot = 0; slot < slots; ++slot) {
          const float weight = chi_squared * basis[slot];
          float* __restrict target = work.angular + slot * angular_pad;
          for (int base = 0; base < angular_pad; base += kBlock) {
            for (int lane = 0; lane < kBlock; ++lane) {
              target[base + lane] += weight * amplitude[base + lane];
            }
          }
        }
      }
    }

    const float scalar_divisor = std::sqrt(scalar_mass + arguments.degree_floor);
    const float angular_divisor = std::sqrt(angular_mass + arguments.degree_floor);
    const float inverse_scalar = 1.0f / scalar_divisor;
    const float inverse_angular = 1.0f / angular_divisor;
    float* moments = work.moments;
    for (int channel = 0; channel < layout.channels; ++channel) {
      moments[channel] = work.scalar[channel] * inverse_scalar;
    }
    for (int degree = 1; degree <= LMAX; ++degree) {
      const int width = layout.degree_channels[degree];
      float* target = moments + layout.degree_offset(degree);
      for (int component = 0; component < components(degree); ++component) {
        const float* source =
            work.angular + angular_slot(degree, component) * angular_pad;
        for (int channel = 0; channel < width; ++channel) {
          target[component * width + channel] = source[channel] * inverse_angular;
        }
      }
    }

    float* state = arguments.state_out + node * layout.state_stride;
    state[0] = scalar_divisor;
    state[1] = angular_divisor;
    std::memcpy(state + 2, moments, sizeof(float) * layout.moment_width);
    readout_forward<LMAX>(arguments, layout, moments, scalar_divisor,
                          angular_divisor, center_type, work.readout,
                          arguments.descriptor + node * layout.output_width);
  }
}

/// Emit the edge cotangent of one node range.
template <int LMAX, bool HAS_MODES, bool BRIDGED>
void backward_scan(const Arguments& arguments,
                   const Layout& layout,
                   int64_t node_begin,
                   int64_t node_end) {
  const int padded = layout.padded_channels;
  const int angular_pad = padded_width(layout.degree_channels[1]);
  const int slots = angular_components(LMAX);
  const int slot_pad = padded_width(slots);
  ScanWorkspace work(layout, angular_pad, slot_pad);
  float basis[angular_components(kMaxDegree)];
  float basis_cotangent[angular_components(kMaxDegree)];
  float mass_cotangent[2];

  for (int64_t node = node_begin; node < node_end; ++node) {
    const float* state = arguments.saved_state + node * layout.state_stride;
    const float scalar_divisor = state[0];
    const float angular_divisor = state[1];
    const float* gradient = arguments.descriptor_gradient + node * layout.output_width;
    for (int output = 0; output < layout.output_width; ++output) {
      work.calibrated[output] = gradient[output] * arguments.output_inv_std[output];
    }
    readout_backward<LMAX>(arguments, layout, work.calibrated, state + 2,
                           scalar_divisor, angular_divisor, work.readout,
                           work.moments, mass_cotangent);

    std::fill(work.scalar, work.scalar + padded, 0.0f);
    std::fill(work.angular, work.angular + slots * angular_pad, 0.0f);
    std::fill(work.transposed, work.transposed + angular_pad * slot_pad, 0.0f);
    std::memcpy(work.scalar, work.moments,
                sizeof(float) * layout.channels);
    for (int degree = 1; degree <= LMAX; ++degree) {
      const int width = layout.degree_channels[degree];
      const float* source = work.moments + layout.degree_offset(degree);
      for (int component = 0; component < components(degree); ++component) {
        const int slot = angular_slot(degree, component);
        float* target = work.angular + slot * angular_pad;
        for (int channel = 0; channel < width; ++channel) {
          const float value = source[component * width + channel];
          target[channel] = value;
          work.transposed[channel * slot_pad + slot] = value;
        }
      }
    }

    const int64_t center_type = arguments.atype[node];
    const bool real_center = center_type < layout.type_count - 1;
    // Only a bridged specialization carries the analytical pair potential,
    // and its descriptor-only backward still runs without one. Half of every
    // pair energy belongs to the destination, so the half and the node's
    // energy cotangent fold into one weight of the radial slope.
    const bool has_pair = BRIDGED && arguments.pair_table != nullptr;
    const float pair_weight =
        has_pair ? 0.5f * static_cast<float>(arguments.pair_seed[node]) : 0.0f;
    float pair_energy = 0.0f;
    for (int64_t entry = arguments.row_ptr[node];
         entry < arguments.row_ptr[node + 1]; ++entry) {
      const int64_t edge = payload_slot(arguments, entry);
      float* target = arguments.edge_gradient + 3 * edge;
      EdgeGeometry geometry;
      const auto contribution =
          real_center ? resolve_edge<BRIDGED>(arguments, layout, edge,
                                              center_type, &geometry)
                      : Contribution::None;
      const bool present = contribution != Contribution::None;
      float pair_radial = 0.0f;
      if (present && has_pair) {
        const float* row = arguments.pair_table + kPairRow * geometry.pair;
        const auto term = deepmd::pair_term<1>(
            row, 0, geometry.squared_distance);
        pair_energy += 0.5f * term.energy;
        pair_radial = pair_weight * (term.gradient_scale * geometry.radius);
      }
      if (contribution != Contribution::Descriptor) {
        // Only the pair potential acts on an edge outside the descriptor.
        for (int component = 0; component < 3; ++component) {
          target[component] =
              present ? pair_radial * geometry.direction[component] : 0.0f;
        }
        continue;
      }
      const float* interval =
          arguments.tables->spline.data() + geometry.interval * layout.spline_stride;
      spline_value<kBlock, true>(interval, geometry.dx, layout.channel_blocks,
                                  work.value, work.slope);
      if (HAS_MODES) {
        spline_value<1, true>(interval + layout.mode_offset,
                                  geometry.dx, layout.modes, work.mixed,
                                  work.mixed + layout.modes);
      }
      film_amplitude<HAS_MODES>(arguments, layout, geometry.pair, work.value,
                                work.mixed, work.amplitude);

      const float chi = geometry.chi;
      const float chi_squared = chi * chi;
      harmonics(geometry.direction[0], geometry.direction[1],
                      geometry.direction[2], basis, HighComponents<LMAX>{});

      // The transposed buffer stores contiguous components for each channel.
      const float* __restrict amplitude = work.amplitude;
      float* __restrict combined = work.combined;
      float* __restrict projection = work.projection;
      contract_rows(work.angular, slots, angular_pad, basis, combined);
      contract_rows(work.transposed, angular_pad, slot_pad, amplitude, projection);
      // The amplitude and the angular cotangent meet in the same contraction
      // the basis cotangent already formed, so the envelope pullback reads it
      // off the components instead of reducing the channel axis again.
      float amplitude_dot = 0.0f;
      for (int slot = 0; slot < slots; ++slot) {
        basis_cotangent[slot] = chi_squared * projection[slot];
        amplitude_dot += basis[slot] * projection[slot];
      }

      const float* __restrict scalar = work.scalar;
      const float* __restrict film =
          arguments.tables->film.data() + geometry.pair * 2 * padded;
      const float* __restrict slope = work.slope;
      float* __restrict amplitude_cotangent = work.cotangent;
      float envelope_lanes[kBlock];
      float radial_lanes[kBlock];
      for (int lane = 0; lane < kBlock; ++lane) {
        envelope_lanes[lane] = 0.0f;
        radial_lanes[lane] = 0.0f;
      }
      // The amplitude cotangent, the envelope pullback and the radial
      // pullback all sweep the channel axis once, so they share it. Only the
      // leading blocks carry an angular contribution, which keeps both halves
      // free of a per-channel predicate.
      //
      // Both pullbacks accumulate one partial sum per lane and are folded
      // once, after the sweep. A scalar accumulator would forbid vectorizing
      // the sweep at all: reassociating a floating-point sum is not a
      // transformation a compiler may make unbidden, so the whole loop would
      // fall back to scalar arithmetic over every channel.
      for (int base = 0; base < padded; base += kBlock) {
        const bool angular_block = base < angular_pad;
        for (int lane = 0; lane < kBlock; ++lane) {
          const int channel = base + lane;
          const float value =
              (angular_block ? chi_squared * combined[channel] : 0.0f) +
              chi * scalar[channel];
          amplitude_cotangent[channel] = value;
          envelope_lanes[lane] += scalar[channel] * amplitude[channel];
          radial_lanes[lane] += value * film[channel] * slope[channel];
        }
      }
      // Both the spline and the envelope use the clamped separation.
      // The envelope slope includes the clamp derivative. The pair
      // potential uses the original displacement.
      float envelope_accumulator = 0.0f;
      float table_gradient = 0.0f;
      for (int lane = 0; lane < kBlock; ++lane) {
        envelope_accumulator += envelope_lanes[lane];
        table_gradient += radial_lanes[lane];
      }
      if (HAS_MODES) {
        const float* __restrict mixing =
            arguments.tables->mixing.data() + geometry.pair * layout.modes * padded;
        const float* __restrict mode_slope = work.mixed + layout.modes;
        for (int mode = 0; mode < layout.modes; ++mode) {
          const float* __restrict line = mixing + mode * padded;
          float mode_lanes[kBlock];
          for (int lane = 0; lane < kBlock; ++lane) {
            mode_lanes[lane] = 0.0f;
          }
          for (int base = 0; base < padded; base += kBlock) {
            for (int lane = 0; lane < kBlock; ++lane) {
              mode_lanes[lane] +=
                  amplitude_cotangent[base + lane] * line[base + lane];
            }
          }
          float mode_projection = 0.0f;
          for (int lane = 0; lane < kBlock; ++lane) {
            mode_projection += mode_lanes[lane];
          }
          table_gradient += mode_projection * mode_slope[mode];
        }
      }
      const float radial =
          pair_radial + table_gradient * geometry.chain +
          (envelope_accumulator + 2.0f * chi * mass_cotangent[0] +
           4.0f * chi * chi_squared * mass_cotangent[1] +
           2.0f * chi * amplitude_dot) *
              geometry.chi_slope;

      float direction_cotangent[3];
      harmonics_backward(geometry.direction[0], geometry.direction[1],
                               geometry.direction[2], basis_cotangent,
                               direction_cotangent, HighComponents<LMAX>{});
      const float radial_part = direction_cotangent[0] * geometry.direction[0] +
                                direction_cotangent[1] * geometry.direction[1] +
                                direction_cotangent[2] * geometry.direction[2];
      const float inverse_radius = 1.0f / geometry.radius;
      for (int component = 0; component < 3; ++component) {
        target[component] =
            radial * geometry.direction[component] +
            inverse_radius * (direction_cotangent[component] -
                              radial_part * geometry.direction[component]);
      }
    }
    if (has_pair) {
      arguments.pair_energy[node] += static_cast<double>(pair_energy);
    }
  }
}

}  // namespace
