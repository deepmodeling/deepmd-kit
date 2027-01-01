// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pair_style.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

using namespace LAMMPS_NS;

namespace {
using Range = Kokkos::RangePolicy<LMPDeviceType>;

// Periodic images on a single rank already reference their owners. Row
// transfers have no copies, and a frame reduction has just one summand.
DP_Partition local_partition(int64_t owned, uint64_t generation) {
  DP_Partition local{};
  local.size = 1;
  local.owned_count = owned;
  local.generation = generation;
  local.read_rows = [](void*, const DP_View*, DP_Buffer* copies,
                       const DP_Stream*) -> DP_Status {
    return copies->layout.shape[0] ? DP_INVALID_ARGUMENT : DP_OK;
  };
  local.add_to_owners = [](void*, const DP_View* copies, DP_Buffer*,
                           const DP_Stream*) -> DP_Status {
    return copies->layout.shape[0] ? DP_INVALID_ARGUMENT : DP_OK;
  };
  local.frame_sum = [](void*, const DP_View* share, DP_Buffer* whole,
                       const DP_Stream* stream) -> DP_Status {
    const auto& layout = share->layout;
    const auto count = std::accumulate(layout.shape, layout.shape + layout.rank,
                                       size_t{1}, std::multiplies<>());
    const auto bytes =
        count * (layout.dtype == DP_FLOAT32 ? sizeof(float) : sizeof(double));
    const auto handle = static_cast<cudaStream_t>(stream->handle);
    return cudaMemcpyAsync(whole->data, share->data, bytes,
                           cudaMemcpyDeviceToDevice, handle) == cudaSuccess
               ? DP_OK
               : DP_RUNTIME_ERROR;
  };
  local.agree = [](void*, DP_Status status, DP_Status* common) -> DP_Status {
    *common = status;
    return DP_OK;
  };
  return local;
}

template <class View>
void reserve(View& values, size_t count, const char* name) {
  if (values.extent(0) < count) {
    values =
        View(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)),
             count);
  }
}

template <class View, class T>
void upload(View& values, const T* ptr, size_t count, const char* name) {
  reserve(values, count, name);
  auto part = Kokkos::subview(values, Kokkos::make_pair(size_t{0}, count));
  auto host = Kokkos::create_mirror_view(part);
  std::copy_n(ptr, count, host.data());
  Kokkos::deep_copy(part, host);
}

template <class View>
DP_View view(const View& values,
             DP_Device device,
             int dtype,
             uint32_t rank,
             const int64_t* shape) {
  return {values.data(),
          {device, dtype, rank, shape, nullptr,
           values.span() * sizeof(typename View::value_type)}};
}

template <class Reals, class Floats>
DP_View real_view(Reals values,
                  Floats& converted,
                  DP_Device device,
                  int dtype,
                  uint32_t rank,
                  const int64_t* shape) {
  if (dtype == DP_FLOAT64) {
    return view(values, device, dtype, rank, shape);
  }
  const auto extent =
      std::accumulate(shape, shape + rank, int64_t{1}, std::multiplies<>());
  reserve(converted, extent, "deepmd:float_input");
  const auto dest = converted;
  Kokkos::parallel_for(
      "deepmd:cast", Range(0, extent), KOKKOS_LAMBDA(const int64_t i) {
        dest(i) = static_cast<float>(values(i));
      });
  return view(converted, device, dtype, rank, shape);
}

template <class T>
auto download(const T* data, size_t size) {
  using View = Kokkos::View<const T*, LMPDeviceType, Kokkos::MemoryUnmanaged>;
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                             View(data, size));
}

struct Distance {
  double limit2;
  std::decay_t<decltype(std::declval<AtomKokkos&>().k_x.view<LMPDeviceType>())>
      x;
  KOKKOS_INLINE_FUNCTION
  bool inside(int i, int j) const {
    const double a = x(j, 0) - x(i, 0), b = x(j, 1) - x(i, 1),
                 c = x(j, 2) - x(i, 2);
    return a * a + b * b + c * c < limit2;
  }
};
}  // namespace

PairDeepMDKokkos::DeviceField PairDeepMDKokkos::field(
    const DP_OutputView& output, size_t count) {
  const auto& layout = output.values.layout;
  if (layout.device.kind != DP_CUDA ||
      (layout.dtype != DP_FLOAT32 && layout.dtype != DP_FLOAT64) ||
      output.row_map ||
      std::accumulate(layout.shape, layout.shape + layout.rank, size_t{1},
                      std::multiplies<>()) != count) {
    throw deepmd::Error(DP_INVALID_PROGRAM,
                        "Invalid CUDA output shape or type.");
  }
  return {
      layout.dtype == DP_FLOAT64
          ? static_cast<const double*>(output.values.data)
          : nullptr,
      layout.dtype == DP_FLOAT32 ? static_cast<const float*>(output.values.data)
                                 : nullptr,
      output.valid ? static_cast<const uint8_t*>(output.valid->data) : nullptr};
}

PairDeepMDKokkos::PairDeepMDKokkos(LAMMPS* lmp, ModelStyle style)
    : PairDeepMD(lmp, style), mapping(lmp) {
  static_assert(((X_MASK | V_MASK | F_MASK) & (SP_MASK | FM_MASK | FML_MASK)) ==
                0);
  atomKK = dynamic_cast<AtomKokkos*>(atom);
  if (!atomKK) {
    error->all(FLERR, "DeePMD Kokkos styles require -k on.");
  }
  kokkosable = 1;
  execution_space = ExecutionSpaceFromDevice<LMPDeviceType>::space;
  const auto space = Kokkos::Cuda();
  stream = {{DP_CUDA, space.cuda_device()}, space.cuda_stream()};
  datamask_read = X_MASK | TYPE_MASK | F_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  if (style == ModelStyle::DPA4Spin) {
    datamask_read |= SP_MASK | FM_MASK;
    datamask_modify |= FM_MASK;
  }
}

void PairDeepMDKokkos::init_style() {
  PairDeepMD::init_style();
  if (comm->nprocs == 1 && atom->map_style == Atom::MAP_NONE) {
    error->all(FLERR, "DeePMD Kokkos requires atom_modify map yes.");
  }
  auto* request = neighbor->find_request(this);
  request->set_kokkos_device(true);
  request->set_kokkos_host(false);
  request->enable_full();
  datamask_read &= ~TAG_MASK;
  type_maps.resize(models.size());
  for (size_t i = 0; i < models.size(); ++i) {
    const auto& model = models[i];
    if (quantity(model.conditions->inputs, model.conditions->input_count,
                 "stable_ids")) {
      if (!atom->tag_enable) {
        error->all(FLERR, "Ranked DeePMD neighborhoods require atom IDs.");
      }
      datamask_read |= TAG_MASK;
    }
    const auto& map = model.types;
    upload(type_maps[i], map.data(), map.size(), "deepmd:type_map");
  }
  compact = std::find(type_idx_map.begin(), type_idx_map.end(), -1) !=
            type_idx_map.end();
}

int64_t PairDeepMDKokkos::prepare_frame(const StepParameters& parameters) {
  candidate_radius = 0.;
  if (neighbor->ago == 0 || compact || !slots.is_allocated()) {
    atomKK->sync(
        Host, (comm->nprocs == 1 ? TAG_MASK : 0) | (compact ? TYPE_MASK : 0));
    mapping.index_atoms(type_idx_map);
    upload(rows, mapping.rows.data(), mapping.rows.size(), "deepmd:rows");
    upload(slots, mapping.slots.data(), mapping.slots.size(), "deepmd:slots");
  }
  if (parameters.atomic_width) {
    const auto sorted = mapping.exchange.copy_conditions(
        parameters.atomic, parameters.atomic_width, mapping.rows);
    upload(atomic, sorted.data(), sorted.size(), "deepmd:aparam");
  }
  atomKK->sync(execution_space, datamask_read);
  const auto count = mapping.rows.size();
  reserve(positions, 3 * count, "deepmd:positions");
  reserve(types, count, "deepmd:types");
  const bool magnetic = model_style == ModelStyle::DPA4Spin;
  if (magnetic) {
    reserve(moments, 3 * count, "deepmd:moments");
  }
  const auto map = rows;
  const auto coords = positions;
  const auto spin = moments;
  const auto x = atomKK->k_x.view<LMPDeviceType>();
  const auto sp = atomKK->k_sp.view<LMPDeviceType>();
  const auto length = dist_unit_cvt_factor;
  const auto* lo = domain->boxlo;
  Kokkos::Array<double, 3> origin{lo[0], lo[1], lo[2]};
  Kokkos::parallel_for(
      "deepmd:positions", Range(0, count), KOKKOS_LAMBDA(const int64_t k) {
        const int i = map(k);
        for (int d = 0; d < 3; ++d) {
          coords(3 * k + d) = (x(i, d) - origin[d]) / length;
          if (magnetic) {
            spin(3 * k + d) = sp(i, d) * sp(i, 3);
          }
        }
      });
  if (!domain->nonperiodic) {
    const auto matrix = model_cell(*domain, length);
    upload(cell, matrix.data(), 9, "deepmd:cell");
  }
  return static_cast<int64_t>(count);
}

int64_t PairDeepMDKokkos::candidates(double cutoff) {
  if (candidate_radius == cutoff) {
    return edge_count;
  }
  candidate_radius = cutoff;
  const auto* nl = static_cast<NeighListKokkos<LMPDeviceType>*>(list);
  if (!nl) {
    error->all(FLERR, "DeePMD Kokkos requires all neighbor centers.");
  }
  const auto counts = nl->d_numneigh;
  const auto neighbors = nl->d_neighbors;
  const auto map = rows;
  const auto slot = slots;
  const auto x = atomKK->k_x.view<LMPDeviceType>();
  const Distance distance{cutoff * cutoff, x};
  const auto count = mapping.owned;
  if (nl->inum != atom->nlocal) {
    const auto centers = nl->d_ilist;
    size_t present = 0;
    Kokkos::parallel_reduce(
        "deepmd:centers", Range(0, nl->inum),
        KOKKOS_LAMBDA(const int k, size_t& n) { n += slot(centers(k)) >= 0; },
        present);
    if (present != count) {
      error->one(FLERR, "The neighbor list omits a mapped DeePMD center.");
    }
  }
  reserve(offsets, count + 1, "deepmd:offsets");
  const auto starts = offsets;
  int64_t edges = 0;
  // The view passed to the SDK needs the actual edge extent before dispatch.
  Kokkos::parallel_scan(
      "deepmd:offsets", Range(0, count + 1),
      KOKKOS_LAMBDA(const int k, int64_t& next, const bool final) {
        if (final) {
          starts(k) = next;
        }
        if (k == count) {
          return;
        }
        const int i = map(k);
        for (int p = 0; p < counts(i); ++p) {
          const int j = neighbors(i, p) & NEIGHMASK;
          if (slot(j) >= 0 && distance.inside(i, j)) {
            ++next;
          }
        }
      },
      edges);
  reserve(sources, edges, "deepmd:sources");
  reserve(images, 3 * edges, "deepmd:images");
  const auto source = sources;
  const auto shift = images;
  Kokkos::Array<double, 6> inv{};
  std::copy_n(domain->h_inv, 6, inv.data());
  Kokkos::parallel_for(
      "deepmd:edges", Range(0, count), KOKKOS_LAMBDA(const int k) {
        const int i = map(k);
        int64_t edge = starts(k);
        for (int p = 0; p < counts(i); ++p) {
          const int j = neighbors(i, p) & NEIGHMASK;
          if (slot(j) < 0 || !distance.inside(i, j)) {
            continue;
          }
          const int owner = map(slot(j));
          const double a = x(j, 0) - x(owner, 0), b = x(j, 1) - x(owner, 1),
                       c = x(j, 2) - x(owner, 2);
          source(edge) = slot(j);
          shift(3 * edge) = llround(a * inv[0] + b * inv[5] + c * inv[4]);
          shift(3 * edge + 1) = llround(b * inv[1] + c * inv[3]);
          shift(3 * edge + 2) = llround(c * inv[2]);
          ++edge;
        }
      });
  edge_count = edges;
  return edges;
}

deepmd::Result PairDeepMDKokkos::submit_member(
    int index, const OutputRequest& request, const StepParameters& parameters) {
  auto& model = models[index];
  const auto device = stream.device;
  const auto map = rows;
  const auto table = type_maps[index];
  const auto input = atomKK->k_type.view<LMPDeviceType>();
  const auto output = types;
  const int64_t n = mapping.rows.size();
  DP_View stable_ids{};
  const bool ranked = model.input("stable_ids");
  if (ranked) {
    reserve(ids, n, "deepmd:stable_ids");
    const auto tags = atomKK->k_tag.view<LMPDeviceType>();
    const auto dest = ids;
    Kokkos::parallel_for(
        "deepmd:stable_ids", Range(0, n),
        KOKKOS_LAMBDA(const int k) { dest(k) = tags(map(k)); });
    stable_ids = view(ids, device, DP_INT64, 1, &n);
  }
  Kokkos::parallel_for(
      "deepmd:types", Range(0, n),
      KOKKOS_LAMBDA(const int k) { output(k) = table(input(map(k)) - 1); });
  const int64_t m = candidates(model.entry->edge_count
                                   ? model.radius * dist_unit_cvt_factor
                                   : std::numeric_limits<double>::infinity());
  const int64_t xyz[] = {n, 3}, grid[] = {3, 3}, edge_shape[] = {m, 3},
                lines = mapping.owned + 1;
  FrameInputs inputs;
  inputs.positions = real_view(positions, positions32, device,
                               model.input("positions")->dtype, 2, xyz);
  inputs.types = view(types, device, DP_INT64, 1, &n);
  if (const auto* box_spec = model.input("cell")) {
    inputs.cell = real_view(cell, cell32, device, box_spec->dtype, 2, grid);
  }
  const DP_Neighbors neighbors{view(offsets, device, DP_INT64, 1, &lines),
                               view(sources, device, DP_INT64, 1, edge_shape),
                               view(images, device, DP_INT64, 2, edge_shape),
                               ranked ? &stable_ids : nullptr};
  const int64_t one = 1;
  if (parameters.first_atom_type && model.input("first_atom_type")) {
    const int64_t type = model.types[parameters.first_atom_type - 1];
    upload(first_type, &type, 1, "deepmd:first_atom_type");
    inputs.first_type = view(first_type, device, DP_INT64, 1, &one);
  }
  if (const auto* spin = model.input("spin")) {
    inputs.spin = real_view(moments, moments32, device, spin->dtype, 2, xyz);
  }
  const int64_t nf = parameters.frame.size(),
                nc = parameters.charge_spin.size(),
                ap[] = {n, parameters.atomic_width};
  if (nf) {
    upload(params, parameters.frame.data(), nf, "deepmd:fparam");
    inputs.frame = real_view(params, params32, device,
                             model.input("fparam")->dtype, 1, &nf);
  }
  if (nc) {
    upload(charge, parameters.charge_spin.data(), nc, "deepmd:charge_spin");
    inputs.charge = view(charge, device, DP_INT64, 1, &nc);
  }
  if (parameters.atomic_width) {
    inputs.atomic = real_view(atomic, atomic32, device,
                              model.input("aparam")->dtype, 2, ap);
  }
  // Validate the values actually submitted after narrowing. All views use
  // compact row order, so a NULL type never participates. Reduce once for
  // all fields before any domain can enter the program's first exchange.
  const DP_View fields[] = {inputs.positions, inputs.cell, inputs.spin,
                            inputs.frame, inputs.atomic};
  Kokkos::Array<DeviceField, 5> data{};
  Kokkos::Array<int64_t, 5> sizes{};
  int64_t extent = 0;
  for (int i = 0; i < 5; ++i) {
    const auto& layout = fields[i].layout;
    if (!layout.rank) {
      continue;
    }
    sizes[i] = std::accumulate(layout.shape, layout.shape + layout.rank,
                               int64_t{1}, std::multiplies<>());
    extent = std::max(extent, sizes[i]);
    if (layout.dtype == DP_FLOAT64) {
      data[i].real64 = static_cast<const double*>(fields[i].data);
    } else {
      data[i].real32 = static_cast<const float*>(fields[i].data);
    }
  }
  int invalid = 0;
  Kokkos::parallel_reduce(
      "deepmd:validate_inputs", Range(0, extent),
      KOKKOS_LAMBDA(const int64_t k, int& mask) {
        for (int i = 0; i < 5; ++i) {
          if (k < sizes[i] && !Kokkos::isfinite(data[i](k))) {
            mask |= 1 << i;
          }
        }
        // A LAMMPS cell is triangular with strictly positive diagonal.
        if (k < sizes[1] && k % 4 == 0 && data[1](k) <= 0.) {
          mask |= 1 << 1;
        }
      },
      Kokkos::BOr<int>(invalid));
  if (comm->nprocs > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, world);
  }
  if (invalid) {
    const char* names[] = {"positions", "cell", "spin", "fparam", "aparam"};
    for (int i = 0; i < 5; ++i) {
      if (invalid & (1 << i)) {
        error->all(FLERR,
                   "Invalid DeePMD {} after conversion to model precision.",
                   names[i]);
      }
    }
  }
  const auto* partition = mapping.exchange.partition();
  if (!partition && model.entry->layout == DP_DOMAIN) {
    if (comm->nprocs != 1 || mapping.owned != n) {
      throw deepmd::Error(DP_INVALID_ARGUMENT,
                          "A local domain must own every submitted row.");
    }
    const auto local = local_partition(n, ++generation);
    return inputs.evaluate(*model.session, request, neighbors, &local, &stream);
  }
  return inputs.evaluate(*model.session, request, neighbors, partition,
                         &stream);
}

const HostOutput& PairDeepMDKokkos::read_member(int index,
                                                deepmd::Result& result,
                                                const OutputRequest& request,
                                                bool report) {
  auto& out = index == 0 ? driver : comparison;
  // A device dependency suffices for a single domain. Distributed acceptance
  // also requires confirmation on the host that production has completed.
  result.wait(mapping.exchange.partition() ? nullptr : &stream);
  if (request.has("virial")) {
    read_host(result.get_output("virial"), 9, out.virial);
  }
  const auto force = result.get_output("force");
  if (report) {
    read_host(force, 3, out.force);
  }
  if (request.has("force_mag")) {
    const auto moment = result.get_output("force_mag");
    if (report) {
      read_host(moment, 3, out.magnetic, &out.magnetic_valid);
    }
    if (index == 0) {
      magnetic_forces = field(moment, mapping.owned * 3);
    }
  }
  if (index != 0) {
    result.release(&stream);
    return out;
  }
  forces = field(force, mapping.owned * 3);
  if (request.has("energy")) {
    read_host(result.get_output("energy"), 1, out.energy);
  }
  if (request.has("atom_energy")) {
    read_host(result.get_output("atom_energy"), 1, out.atom_energy);
  }
  if (request.has("atom_virial")) {
    read_host(result.get_output("atom_virial"), 9, out.atom_virial);
  }
  return out;
}

void PairDeepMDKokkos::read_host(const DP_OutputView& output,
                                 int width,
                                 std::vector<double>& destination,
                                 std::vector<uint8_t>* valid) {
  const auto distribution = output.distribution;
  const bool atomic = distribution == DP_OWNED_ROWS;
  if (distribution == DP_WHOLE_FRAME && comm->me != 0) {
    destination.assign(width, 0.);
    return;
  }
  const auto count = atomic ? mapping.owned : 1;
  const auto src = field(output, count * width);
  const auto values64 = download(src.real64, src.real64 ? count * width : 0);
  const auto values32 = download(src.real32, src.real32 ? count * width : 0);
  const auto mask = download(src.valid, src.valid ? count : 0);
  const void* values = src.real64 ? static_cast<const void*>(values64.data())
                                  : static_cast<const void*>(values32.data());
  mapping.unpack(output, width, values, src.valid ? mask.data() : nullptr,
                 destination, valid);
}

void PairDeepMDKokkos::stage_forces() {
  const auto count = mapping.owned;
  const auto f = atomKK->k_f.view<LMPDeviceType>();
  const auto fm = atomKK->k_fm.view<LMPDeviceType>();
  const auto sp = atomKK->k_sp.view<LMPDeviceType>();
  const auto map = rows;
  const auto spatial = forces;
  const bool magnetic = model_style == ModelStyle::DPA4Spin;
  const auto moments = magnetic_forces;
  const double factor = scale[1][1] * force_unit_cvt_factor;
  const double precession = scale[1][1] * precession_unit_cvt_factor;
  // Check the value in the accumulator precision, including any preexisting
  // forces. Three codes per row distinguish a missing spatial force from
  // nonfinite spatial and magnetic forces in a single scalar reduction.
  const auto width = magnetic ? 6 : 3;
  reserve(pending, width * count, "deepmd:pending_forces");
  const auto next = pending;
  int64_t invalid;
  Kokkos::parallel_reduce(
      "deepmd:stage_forces", Range(0, count),
      KOKKOS_LAMBDA(const int64_t k, int64_t& first) {
        if (spatial.valid && !spatial.valid[k]) {
          first = Kokkos::min(first, 3 * k);
          return;
        }
        const auto i = map(k);
        const bool active = magnetic && (!moments.valid || moments.valid[k]);
        for (int d = 0; d < 3; ++d) {
          auto& force = next(width * k + d);
          force = f(i, d) + factor * spatial(3 * k + d);
          if (!Kokkos::isfinite(force)) {
            first = Kokkos::min(first, 3 * k + 1);
          }
          if (active) {
            auto& field = next(width * k + d + 3);
            field = fm(i, d) + precession * sp(i, 3) * moments(3 * k + d);
            if (!Kokkos::isfinite(field)) {
              first = Kokkos::min(first, 3 * k + 2);
            }
          }
        }
      },
      Kokkos::Min<int64_t>(invalid));
  if (invalid != std::numeric_limits<int64_t>::max()) {
    throw deepmd::Error(
        DP_INVALID_PROGRAM,
        fmt::format("{} DeePMD output {} at row {}",
                    invalid % 3 == 0 ? "Invalid" : "Nonfinite",
                    invalid % 3 == 2 ? "force_mag" : "force", invalid / 3)
            .c_str());
  }
}

void PairDeepMDKokkos::tally() {
  const auto f = atomKK->k_f.view<LMPDeviceType>();
  const auto fm = atomKK->k_fm.view<LMPDeviceType>();
  const auto map = rows;
  const auto next = pending;
  const bool magnetic = model_style == ModelStyle::DPA4Spin;
  const auto valid = magnetic_forces.valid;
  const auto width = magnetic ? 6 : 3;
  Kokkos::parallel_for(
      "deepmd:tally", Range(0, mapping.owned), KOKKOS_LAMBDA(const int64_t k) {
        const auto i = map(k);
        for (int d = 0; d < 3; ++d) {
          f(i, d) = next(width * k + d);
          if (magnetic && (!valid || valid[k])) {
            fm(i, d) = next(width * k + 3 + d);
          }
        }
      });
  tally_scalars(driver);
  atomKK->modified(execution_space, datamask_modify);
}
