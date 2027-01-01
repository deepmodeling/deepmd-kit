// SPDX-License-Identifier: LGPL-3.0-or-later
#include <array>
#include <filesystem>
#include <string>

#include "water.h"

namespace {
using namespace deepmd_test;

// Replace the directory entry after opening the program and before loading
// any runner. A session must still read the original, already opened archive.
deepmd::Program open_water(const std::string& directory) {
  namespace fs = std::filesystem;
  const auto path = fs::current_path() / "pinned.pt2";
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
  deepmd::Session session(program,
                          entry(program, DP_OPEN, DP_CANDIDATES).entry_id, cpu);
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

void edge_counts(const std::string& directory) {
  deepmd::Program program(directory + "/deeppot_dpa1_graph.pt2");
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
  double cell[] = {13, 0, 0, 1.5, 13, 0, 0, 0, 13};
  DP_View xyz{positions, call.frames.positions->layout};
  DP_View box{cell, call.frames.cell->layout};
  call.frames.positions = &xyz;
  call.frames.cell = &box;
  const auto evaluate = [&](double dx, double shear) {
    std::copy_n(initial, 18, positions);
    positions[0] += dx;
    // Transform x by x + shear*y in both the positions and cell rows.
    for (int i = 0; i < 18; i += 3) {
      positions[i] += shear * positions[i + 1];
    }
    cell[3] = 1.5 + 13 * shear;
    return session.evaluate(call);
  };
  auto result = evaluate(0., 0.);
  const auto energy = [&](double dx, double shear) {
    return values(evaluate(dx, shear), "energy", 1)[0];
  };
  for (double step : {1e-5, 5e-6}) {
    const double force = (energy(-step, 0) - energy(step, 0)) / (2 * step);
    const double virial = (energy(0, -step) - energy(0, step)) / (2 * step);
    compare("force", values(result, "force", 18), &force, 1, 1e-6);
    compare("virial", values(result, "virial", 9) + 1, &virial, 1, 1e-6);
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
  edge_counts(directory);
  for (const auto name :
       {"dpa1", "dpa1_graph", "dpa2", "dpa2_graph", "dpa3", "dpa4_graph"}) {
    water_model(directory + "/deeppot_" + name);
  }
}
