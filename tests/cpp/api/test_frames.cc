// SPDX-License-Identifier: LGPL-3.0-or-later
#include <array>
#include <filesystem>
#include <random>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

namespace fs = std::filesystem;

struct ArchiveSample {
  const fs::path directory =
      fs::temp_directory_path() /
      ("deepmd-" + std::to_string(std::random_device{}()));
  const fs::path path = directory / "pinned.pt2";

  ArchiveSample() {
    check(fs::create_directory(directory), "Archive directory already exists");
  }

  ~ArchiveSample() {
    std::error_code error;
    fs::remove(path, error);
    fs::remove(directory, error);
    if (error) {
      std::cerr << "Cannot remove " << directory << ": " << error.message()
                << '\n';
    }
  }
};

// Replace the directory entry after opening the program and before loading
// any runner. A session must still read the original, already opened archive.
deepmd::Program open_water(const std::string& directory) {
  ArchiveSample archive;
  const auto& path = archive.path;
  fs::copy_file(directory + "/deeppot_sea.pt2", path);
  deepmd::Program program(path.string());
  fs::remove(path);
  fs::copy_file(directory + "/fparam_aparam.pt2", path);
  deepmd::Program other(path.string());
  fs::remove(path);
  const auto& info = program.describe();
  check(info.type_count == 2 && std::string(info.type_map[0]) == "O" &&
            std::string(info.type_map[1]) == "H" && info.cutoff == 6.,
        "Unexpected water program");
  check(other.describe().type_count == 1 &&
            std::string(info.identity) != other.describe().identity,
        "Reopening the path did not expose the replacement");
  return program;
}

void packed(const deepmd::Program& program) {
  const auto* id = entry(program, DP_OPEN, DP_CANDIDATES).entry_id;
  check(!program.single_domain(id), "Unexpected domain preference for water");
  reject(DP_INVALID_ARGUMENT,
         [&] { program.single_domain(entry(program, DP_OPEN).entry_id); });
  reject(DP_UNSUPPORTED, [&] { program.single_domain(""); });
  deepmd::Session session(program, id, cpu);
  deepmd::Session single(program, entry(program, DP_OPEN).entry_id, cpu);
  // Include an isolated atom and pairs outside the cutoff. The second
  // frame starts at slot 3 in the original input, but at 5 after padding.
  std::array<double, 3> positions[8] = {{0},   {1},   {2}, {0.5},
                                        {1.2}, {2.1}, {8}, {20}};
  int64_t types[] = {0, 1, 1, 1, 0, 1, 0, 1};
  int64_t ranges[] = {0, 3, 8};
  int64_t offsets[] = {0, 2, 4, 6, 9, 12, 15, 18, 18};
  int64_t sources[] = {1, 2, 2, 0, 0, 1, 4, 5, 6, 5, 6, 3, 6, 3, 4, 3, 4, 5};
  int64_t shifts[18][3]{};
  const int64_t slots[] = {8, 3}, rows[] = {9}, edges[] = {18, 3};
  DP_View xyz{positions,
              {cpu, DP_FLOAT64, 2, slots, nullptr, sizeof positions}};
  DP_View boundaries{ranges,
                     {cpu, DP_INT64, 1, slots + 1, nullptr, sizeof ranges}};
  DP_Neighbors candidates{
      {offsets, {cpu, DP_INT64, 1, rows, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, edges, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, edges, nullptr, sizeof shifts}},
      nullptr};
  double forces[24];
  std::fill_n(forces, 24, 42.);
  uint8_t valid[8]{};
  DP_Buffer force{forces, xyz.layout};
  DP_Buffer mask{valid, {cpu, DP_BOOL, 1, slots, nullptr, sizeof valid}};
  DP_OutputRequest outputs[] = {{"energy", nullptr, nullptr},
                                {"force", &force, &mask}};
  auto call = water<2>(DP_OPEN);
  call.frames.positions = &xyz;
  call.frames.atom_types = {types,
                            {cpu, DP_INT64, 1, slots, nullptr, sizeof types}};
  call.frames.slot_offsets = &boundaries;
  call.outputs = outputs;
  call.output_count = std::size(outputs);
  call.neighbors = &candidates;

  // A rejected submission cannot touch either caller-owned destination.
  auto invalid = [&] {
    reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
    check(std::all_of(std::begin(forces), std::end(forces),
                      [](double x) { return x == 42.; }) &&
              std::none_of(std::begin(valid), std::end(valid),
                           [](uint8_t v) { return v; }),
          "Rejected call modified outputs");
  };
  sources[4] = 3;
  invalid();
  sources[4] = 0;
  offsets[1] = 5;
  invalid();
  offsets[1] = 2;
  shifts[0][0] = 1;
  invalid();
  shifts[0][0] = 0;

  auto batch = session.evaluate(call);
  const auto f = batch.get_output("force");
  check(f.values.data == forces && f.valid && f.valid->data == valid &&
            std::all_of(std::begin(valid), std::end(valid),
                        [](auto v) { return v; }),
        "Packed outputs did not preserve the original slots");
  check_shape(f.values, {8, 3});
  check_shape(*f.valid, {8});
  for (int i = 0; i < 2; ++i) {
    const int64_t start = ranges[i], n = ranges[i + 1] - start;
    const int64_t shape[] = {n, 3};
    DP_View frame{
        positions + start,
        {cpu, DP_FLOAT64, 2, shape, nullptr, n * sizeof positions[0]}};
    auto one = water(DP_OPEN);
    one.frames.positions = &frame;
    one.frames.atom_types = {
        types + start, {cpu, DP_INT64, 1, shape, nullptr, n * sizeof types[0]}};
    auto result = single.evaluate(one);
    compare("energy", values(batch, "energy", 2) + i,
            values(result, "energy", 1), 1);
    compare("force", forces + 3 * start, values(result, "force", 3 * n), 3 * n);
  }

  // Reuse every input address and size, reversing the two unequal frames.
  // The first result still owns its original row layout and frame energies.
  ranges[1] = 5;
  const int64_t reversed[] = {0, 3, 6, 9, 12, 12, 14, 16, 18};
  std::copy_n(reversed, 9, offsets);
  std::rotate(positions, positions + 3, positions + 8);
  std::rotate(types, types + 3, types + 8);
  std::rotate(sources, sources + 6, sources + 18);
  for (auto& source : sources) {
    source = (source + 5) % 8;
  }
  outputs[1] = {"force", nullptr, nullptr};
  auto swapped = session.evaluate(call);
  const auto* shifted = values(swapped, "force", 24);
  compare("force", shifted, forces + 9, 15);
  compare("force", shifted + 15, forces, 9);
  for (int i = 0; i < 2; ++i) {
    compare("energy", values(swapped, "energy", 2) + i,
            values(batch, "energy", 2) + 1 - i, 1);
  }
}

void selected_slots(const deepmd::Program& program) {
  const auto& selected = entry(program, DP_OPEN, DP_SELECTED);
  const auto& padded = entry(program, DP_OPEN);
  check(selected.neighbor_slot_count == 2 && selected.neighbor_slots &&
            selected.neighbor_slots[0] == 46 &&
            selected.neighbor_slots[1] == 92 && padded.neighbor_slot_count == 0,
        "Incorrect SE-A slot declaration");
  deepmd::Session external(program, selected.entry_id, cpu);
  deepmd::Session full(program, padded.entry_id, cpu);
  constexpr int64_t width = 46 + 92;
  const int64_t shape[] = {8, 3}, rows = 9, edges[] = {8 * width, 3};
  const int64_t ranges[] = {0, 3, 8}, types[] = {0, 1, 0, 0, 0, 1, 1, -1};
  double positions[8][3] = {{0}, {10}, {0.25}, {0}, {0.25}, {10}, {20}, {0}};
  const DP_View xyz{positions,
                    {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof positions}};
  const DP_View boundaries{
      ranges, {cpu, DP_INT64, 1, shape + 1, nullptr, sizeof ranges}};
  int64_t offsets[9], sources[8 * width], shifts[8 * width][3]{};
  for (int i = 0; i <= 8; ++i) {
    offsets[i] = i * width;
  }
  std::fill_n(sources, 8 * width, -1);
  sources[0] = 2;
  sources[2 * width] = 0;
  sources[3 * width + 1] = 4;
  sources[4 * width + 1] = 3;
  DP_Neighbors neighbors{
      {offsets, {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, edges, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, edges, nullptr, sizeof shifts}},
      nullptr};
  auto call = water<2>(DP_OPEN);
  call.frames.positions = &xyz;
  call.frames.atom_types = {types,
                            {cpu, DP_INT64, 1, shape, nullptr, sizeof types}};
  call.frames.slot_offsets = &boundaries;
  double forces[24];
  uint8_t valid[8]{};
  DP_Buffer force{forces, xyz.layout};
  DP_Buffer mask{valid, {cpu, DP_BOOL, 1, shape, nullptr, sizeof valid}};
  DP_OutputRequest outputs[] = {{"energy", nullptr, nullptr},
                                {"virial", nullptr, nullptr},
                                {"force", &force, &mask}};
  call.outputs = outputs;
  call.output_count = std::size(outputs);
  call.neighbors = &neighbors;
  const auto invalid = [&] {
    std::fill_n(forces, 24, 42.);
    std::fill_n(valid, 8, 0);
    reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });
    check(std::all_of(std::begin(forces), std::end(forces),
                      [](double x) { return x == 42.; }) &&
              std::none_of(std::begin(valid), std::end(valid),
                           [](uint8_t v) { return v; }),
          "Rejected selected slots modified outputs");
  };
  sources[2 * width] = 3;
  invalid();
  sources[2 * width] = 0;
  for (int64_t bad : {5, 7, -2, 8}) {
    sources[3 * width + 1] = bad;
    invalid();
  }
  sources[3 * width + 1] = 4;
  ++offsets[4];
  invalid();
  --offsets[4];
  neighbors.stable_ids = &call.frames.atom_types;
  invalid();
  neighbors.stable_ids = nullptr;

  // For r <= 0.5 the cutoff switch is unity. Doubling both statistics
  // in column one gives the column-zero environment at twice the distance.
  // Its force therefore doubles and its virial stays unchanged.
  auto reference = call;
  reference.neighbors = nullptr;
  request_energy(reference);
  reference.output_count = 4;
  for (int column : {1, 0}) {
    positions[4][0] = column ? 0.5 : 0.25;
    const auto expected = full.evaluate(reference);
    positions[4][0] = 0.25;
    const auto result = external.evaluate(call);
    compare("energy", values(result, "energy", 2),
            values(expected, "energy", 2), 2);
    compare("virial", values(result, "virial", 18),
            values(expected, "virial", 18), 18);
    const auto* f = values(expected, "force", 24);
    check(std::abs(f[9]) > 1e-6 && valid[3] && valid[4] && !valid[7],
          "Missing oxygen response or misplaced validity");
    for (int i = 0; i < 24; ++i) {
      const double value = f[i] * (column && i >= 9 ? 2 : 1);
      compare("force", forces + i, &value, 1);
    }
    if (column) {
      sources[2 * width] = 3;
      invalid();
      sources[2 * width] = 0;
      for (int center : {3, 4}) {
        std::swap(sources[center * width], sources[center * width + 1]);
      }
    }
  }
}

// Each frame contains the same six sites. Move the three vacant slots
// across the occupied block without reallocating any candidate arrays.
void packed_vacancies(const deepmd::Program& program) {
  deepmd::Session session(program,
                          entry(program, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
  deepmd::Session single(program, entry(program, DP_OPEN).entry_id, cpu);
  const auto one = water(DP_OPEN);
  const auto compact = single.evaluate(one);
  const WaterNeighbors list(DP_OPEN);
  const int64_t shape[] = {18, 3}, ranges[] = {0, 9, 18};
  const int64_t rows = 19, edges[] = {60, 3};
  double xyz[54]{};
  int64_t types[18], offsets[19], sources[60], shifts[60][3]{};
  const DP_View positions{xyz,
                          {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof xyz}};
  const DP_View boundaries{
      ranges, {cpu, DP_INT64, 1, shape + 1, nullptr, sizeof ranges}};
  const DP_Neighbors candidates{
      {offsets, {cpu, DP_INT64, 1, &rows, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, edges, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, edges, nullptr, sizeof shifts}},
      nullptr};
  auto call = water<2>(DP_OPEN);
  call.frames.positions = &positions;
  call.frames.atom_types = {types,
                            {cpu, DP_INT64, 1, shape, nullptr, sizeof types}};
  call.frames.slot_offsets = &boundaries;
  call.neighbors = &candidates;
  const auto place = [&](int frame, int leading) {
    const int start = 9 * frame, first = start + leading;
    std::fill_n(types + start, 9, -1);
    std::copy_n(static_cast<const int64_t*>(one.frames.atom_types.data), 6,
                types + first);
    std::copy_n(static_cast<const double*>(one.frames.positions->data), 18,
                xyz + 3 * first);
    for (int i = start; i <= start + 9; ++i) {
      offsets[i] = 30 * frame + list.offsets[std::clamp(i - first, 0, 6)];
    }
    for (int i = 0; i < 30; ++i) {
      sources[30 * frame + i] = first + list.source[i];
    }
  };
  const auto verify = [&](const deepmd::Result& result, const int64_t* layout) {
    for (int frame = 0; frame < 2; ++frame) {
      check_water_rows(result, compact, layout, 9 * frame, 9, 18);
      compare("energy", values(result, "energy", 2) + frame,
              values(compact, "energy", 1), 1);
    }
  };
  place(0, 0);
  place(1, 3);
  int64_t original[18];
  std::copy_n(types, 18, original);
  const auto first = session.evaluate(call);
  place(0, 3);
  place(1, 0);
  const auto source = sources[0];
  sources[0] = 9;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  sources[0] = source;
  verify(session.evaluate(call), types);
  verify(first, original);
}

void water_model(const std::string& stem) {
  ExpectedRef reference;
  reference.load(stem + ".expected");
  deepmd::Program program(stem + ".pt2");
  for (const auto boundary : {DP_OPEN, DP_PERIODIC}) {
    deepmd::Session session(
        program, entry(program, boundary, DP_CANDIDATES).entry_id, cpu);
    auto call = water(boundary);
    WaterNeighbors list(boundary);
    const auto candidates = list.view();
    call.neighbors = &candidates;
    auto result = session.evaluate(call);
    check_frames(result, reference,
                 {boundary == DP_PERIODIC ? "pbc" : "nopbc"});
  }
}

void edge_counts(const deepmd::Program& program, const std::string& directory) {
  const auto& info = program.describe();
  check(
      info.citation_count == 2 &&
          std::string(info.citations[0]) ==
              "Zhang_BookChap_NIPS_2018_v31_p4436" &&
          std::string(info.citations[1]) == "Zhang_NpjComputMater_2024_v10_p94",
      "Missing or reordered DPA1 citations");
  deepmd::Session session(program,
                          entry(program, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
  auto call = water(DP_OPEN);
  WaterNeighbors list(DP_OPEN);
  auto candidates = list.view();
  call.neighbors = &candidates;
  const int64_t shape[] = {6, 1};
  double params[6]{};
  const DP_Input unexpected{
      "aparam",
      {params, {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof params}},
      nullptr,
      nullptr};
  call.frames.inputs = &unexpected;
  call.frames.input_count = 1;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  call.frames.input_count = 0;
  auto bulk = session.evaluate(call);

  // Neither the empty frame nor its rejected request may invalidate the
  // earlier prediction. One physical atom with an empty row remains valid.
  int64_t slot[] = {0, 3}, edges[] = {0, 3}, rows[] = {2}, offsets[] = {0, 0};
  DP_View position{call.frames.positions->data,
                   {cpu, DP_FLOAT64, 2, slot, nullptr, 3 * sizeof(double)}};
  call.frames.positions = &position;
  call.frames.atom_types.layout.shape = slot;
  candidates.offsets = {offsets,
                        {cpu, DP_INT64, 1, rows, nullptr, sizeof offsets}};
  candidates.source = {nullptr, {cpu, DP_INT64, 1, edges, nullptr, 0}};
  candidates.image_shifts = {nullptr, {cpu, DP_INT64, 2, edges, nullptr, 0}};
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  // A count beyond 32 bits is representable but exceeds this view.
  // An extent whose byte span overflows is invalid regardless of capacity.
  slot[0] = int64_t{1} << 32;
  reject(DP_INSUFFICIENT_CAPACITY, [&] { session.evaluate(call); });
  slot[0] = INT64_MAX;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });
  slot[0] = 1;
  auto isolated = session.evaluate(call);
  const double zero[3]{};
  compare("force", values(isolated, "force", 3), zero, 3);
  ExpectedRef reference;
  reference.load(directory + "/deeppot_dpa1_graph.expected");
  check_frames(bulk, reference, {"nopbc"});
}

// The two periodic copies are both sources for a single center. Reusing
// these candidates across a cutoff crossing must change the virial even
// though the net force always vanishes.
void self_images(const deepmd::Program& program) {
  deepmd::Session full(program, entry(program, DP_PERIODIC).entry_id, cpu);
  deepmd::Session external(
      program, entry(program, DP_PERIODIC, DP_CANDIDATES).entry_id, cpu);
  const int64_t shape[] = {1, 3}, edge[] = {2, 3};
  const int64_t offsets[] = {0, 2}, sources[] = {0, 0},
                shifts[][3] = {{1, 0, 0}, {-1, 0, 0}};
  const double xyz[] = {0x1p22, 0, 0}, zero[9]{};
  double cell[] = {5, 0, 0, 0, 13, 0, 0, 0, 13};
  auto call = water(DP_PERIODIC);
  const DP_View positions{xyz,
                          {cpu, DP_FLOAT64, 2, shape, nullptr, sizeof xyz}};
  const DP_View lattice{cell, call.frames.cell->layout};
  const DP_Neighbors neighbors{
      {offsets, {cpu, DP_INT64, 1, edge, nullptr, sizeof offsets}},
      {sources, {cpu, DP_INT64, 1, edge, nullptr, sizeof sources}},
      {shifts, {cpu, DP_INT64, 2, edge, nullptr, sizeof shifts}},
      nullptr};
  call.frames.positions = &positions;
  call.frames.atom_types.layout.shape = shape;

  // Equal rows can leave a nonzero determinant after elimination.
  double skew[] = {1, 1, 3, 1, 1, 3, 2, 4, 5};
  const DP_View unresolved{skew, lattice.layout};
  call.frames.cell = &unresolved;
  call.neighbors = &neighbors;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });

  // A valid relative volume does not guarantee a representable volume
  // or inverse. Supplied candidates avoid enumerating an enormous image set.
  // Antisymmetric minors can overflow or cancel in the deployed inverse.
  const double near[] = {8, 7, 15, 8, 7.000000000000001, 15, 3, 10, 8};
  const DP_View cancellation{near, lattice.layout};
  call.frames.cell = &cancellation;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });
  call.frames.cell = &lattice;
  cell[0] = 1e-200;
  cell[4] = cell[8] = 1e160;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });
  for (double side : {1e-119, 1e121}) {
    cell[0] = cell[4] = cell[8] = side;
    reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });
  }
  cell[4] = cell[8] = 13;
  cell[0] = 1e-310;
  reject(DP_INVALID_ARGUMENT, [&] { external.evaluate(call); });

  for (double width : {5., 6.25, 5.}) {
    cell[0] = width;
    call.neighbors = nullptr;
    auto expected = full.evaluate(call);
    call.neighbors = &neighbors;
    auto result = external.evaluate(call);
    compare("energy", values(result, "energy", 1),
            values(expected, "energy", 1), 1);
    compare("force", values(result, "force", 3), zero, 3);
    const auto* virial = values(result, "virial", 9);
    compare("virial", virial, values(expected, "virial", 9), 9);
    if (width > program.describe().cutoff) {
      compare("virial", virial, zero, 9);
    } else {
      check(std::abs(virial[0]) > 1e-8, "Periodic copies did not contribute");
    }
  }
}

void mixed_cells(const deepmd::Program& program) {
  deepmd::Session session(program, entry(program, DP_PERIODIC).entry_id, cpu);
  auto call = water<2>(DP_PERIODIC);
  double cells[][9] = {{13, 0, 0, 0, 13, 0, 0, 0, 13},
                       {2.6, 3.2, 4.3, 2.6, 3.2, 4.3, 2.3, 4.5, 1.4}};
  DP_View lattice{cells, call.frames.cell->layout};
  lattice.layout.strides = nullptr;
  lattice.layout.accessible_bytes = sizeof cells;
  call.frames.cell = &lattice;
  reject(DP_INVALID_ARGUMENT, [&] { session.evaluate(call); });

  // Reversing one lattice vector preserves the set of periodic images.
  std::copy_n(cells[0], 9, cells[1]);
  cells[1][0] = -13;
  const auto batch = session.evaluate(call);
  const auto* energies = values(batch, "energy", 2);
  compare("energy", energies, energies + 1, 1);
}

void derivatives(const deepmd::Program& program) {
  deepmd::Session session(program, entry(program, DP_PERIODIC).entry_id, cpu);
  auto call = water(DP_PERIODIC);
  const auto* initial = static_cast<const double*>(call.frames.positions->data);
  double positions[18];
  double cell[9];
  DP_View xyz{positions, call.frames.positions->layout};
  DP_View box{cell, call.frames.cell->layout};
  call.frames.positions = &xyz;
  call.frames.cell = &box;
  const double initial_cell[] = {13, 0, 0, 1.5, 13, 0, 0, 0, 13};
  const auto evaluate = [&](double dx, int axis, double strain) {
    std::copy_n(initial, 18, positions);
    positions[0] += dx;
    // Transform x by x + strain*r_axis at fixed fractional coordinates.
    for (int i = 0; i < 18; i += 3) {
      positions[i] += strain * initial[i + axis];
    }
    std::copy_n(initial_cell, 9, cell);
    for (int i = 0; i < 9; i += 3) {
      cell[i] = initial_cell[i] + strain * initial_cell[i + axis];
    }
    return session.evaluate(call);
  };
  const auto result = evaluate(0., 0, 0.);
  const auto energy = [&](double dx, int axis, double strain) {
    return values(evaluate(dx, axis, strain), "energy", 1)[0];
  };
  for (double step : {1e-5, 5e-6}) {
    const double force =
        (energy(-step, 0, 0) - energy(step, 0, 0)) / (2 * step);
    check(std::abs(force) > 1e-6, "Insufficient force signal");
    compare("force", values(result, "force", 18), &force, 1, 1e-6);
    for (int axis : {0, 1}) {
      const double virial =
          (energy(0, axis, -step) - energy(0, axis, step)) / (2 * step);
      check(std::abs(virial) > 1e-6, "Insufficient virial signal");
      compare("virial", values(result, "virial", 9) + axis, &virial, 1, 1e-6);
    }
  }
}

}  // namespace

int main(int, char** argv) {
  using namespace deepmd_test;
  const std::string directory = argv[1];
  ExpectedRef reference;
  reference.load(directory + "/deeppot_sea.expected");
  auto opened = open_water(directory);
  auto program = std::move(opened);
  reject(DP_INVALID_ARGUMENT, [&] { opened.describe(); });
  for (const auto boundary : {DP_OPEN, DP_PERIODIC}) {
    deepmd::Session session(program, entry(program, boundary).entry_id, cpu);
    auto call = water(boundary);
    auto result = session.evaluate(call);
    call.output_count = 1;
    auto sites = session.evaluate(call);
    session.close();
    reject(DP_NOT_REQUESTED, [&] { sites.get_output("atom_virial"); });
    check_frames(result, reference,
                 {boundary == DP_PERIODIC ? "pbc" : "nopbc"});
    compare("atom_energy", values(sites, "atom_energy", 6),
            values(result, "atom_energy", 6), 6);
  }
  deepmd::Program limited(directory + "/deeppot_sea_no_atomic_virial.pt2");
  selected_slots(limited);
  deepmd::Session session(limited, entry(limited, DP_PERIODIC).entry_id, cpu);
  auto call = water(DP_PERIODIC);
  DP_OutputRequest unsupported{"atom_virial", nullptr, nullptr};
  call.outputs = &unsupported;
  call.output_count = 1;
  reject(DP_UNSUPPORTED, [&] { session.evaluate(call); });
  call.outputs = water(DP_PERIODIC).outputs;
  auto sites = session.evaluate(call);
  compare("atom_energy", values(sites, "atom_energy", 6),
          reference.get("pbc", "expected_e").data(), 6);
  packed(program);
  mixed_cells(program);
  derivatives(program);
  self_images(program);
  deepmd::Program graph(directory + "/deeppot_dpa1_graph.pt2");
  edge_counts(graph, directory);
  packed_vacancies(graph);
  derivatives(graph);
  for (const auto name :
       {"dpa1", "dpa1_graph", "dpa2", "dpa2_graph", "dpa3", "dpa4_graph"}) {
    water_model(directory + "/deeppot_" + name);
  }
}
