// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <array>
#include <csignal>
#include <cstdint>
#include <deepmd/deepmd.hpp>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <json.hpp>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "protocol.h"
#include "socket.h"

namespace {
using json = nlohmann::json;
using TypeMap = std::map<std::string, int64_t>;
using ipi::header_size;
using ipi::Socket;

uint16_t tcp_port(const json& port) {
  if (!port.is_number_integer() || port < 1 || port > 65535) {
    throw std::invalid_argument("TCP port = " + port.dump() +
                                " must be an integer in [1, 65535].");
  }
  return port.get<uint16_t>();
}

TypeMap read_type_map(const json& config) {
  const auto mapping = config.find("atom_type");
  if (mapping == config.end() || !mapping->is_object()) {
    throw std::invalid_argument(
        "invalid atom_type configuration: expected a JSON object.");
  }
  constexpr int max_index = std::numeric_limits<int>::max();
  TypeMap types;
  for (const auto& entry : mapping->items()) {
    const auto& index = entry.value();
    // Negative JSON integers convert to unsigned values above INT_MAX.
    if (!index.is_number_integer() || index.get<uint64_t>() > max_index) {
      throw std::invalid_argument(
          "atom_type['" + entry.key() + "'] = " + index.dump() +
          " must be an integer in [0, " + std::to_string(max_index) + "].");
    }
    types.emplace(entry.key(), index.get<int>());
  }
  return types;
}

// The XYZ file defines the atom order. Coordinates arrive with each POSDATA.
std::vector<int64_t> read_atom_types(const std::string& file,
                                     const TypeMap& mapping) {
  std::ifstream xyz(file);
  if (!xyz) {
    throw std::runtime_error("cannot open file " + file);
  }
  // The atom count is signed on the wire. Both the coordinate and force
  // fields occupy three doubles per atom.
  constexpr int64_t max_atoms = std::min<uint64_t>(
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<size_t>::max() / (3 * sizeof(double)));
  std::string line;
  std::getline(xyz, line);
  std::istringstream header(line);
  int64_t count;
  if (!(header >> count) || count <= 0 || !(header >> std::ws).eof() ||
      !std::getline(xyz, line)) {
    throw std::invalid_argument(
        "Invalid XYZ header in " + file +
        ". Expected a positive atom count followed by a comment line.");
  }
  if (count > max_atoms) {
    throw std::invalid_argument("Invalid XYZ header in " + file +
                                ". The maximum atom count is " +
                                std::to_string(max_atoms) + ".");
  }
  std::vector<int64_t> types;
  for (int32_t i = 0; i < count; ++i) {
    if (!std::getline(xyz, line)) {
      throw std::invalid_argument(
          "Missing atom " + std::to_string(i + 1) + " in " + file +
          ". Expected one record per atom after the comment line.");
    }
    std::istringstream row(line);
    std::string name, field;
    row >> name;
    int fields = 0;
    while (row >> field) {
      ++fields;
    }
    if (fields != 3 && fields != 6 && fields != 9) {
      throw std::invalid_argument(
          "Invalid XYZ record for atom " + std::to_string(i + 1) + " in " +
          file + ". Expected an atom name followed by 3, 6 or 9 fields.");
    }
    const auto type = mapping.find(name);
    if (type == mapping.end()) {
      throw std::invalid_argument("Unknown atom name '" + name +
                                  "' in coordinate file: no matching entry "
                                  "in atom_type.");
    }
    types.push_back(type->second);
  }
  return types;
}

// i-PI supplies geometry only. The program resolves every other input
// from a model default or a fixed value declared at generation.
bool accepts_input(const DP_Quantity& input) {
  const std::string_view name(input.name);
  if (name == "positions" || name == "cell") {
    return input.dtype == DP_FLOAT64;
  }
  if (name == "atom_types") {
    return input.dtype == DP_INT64;
  }
  return input.default_values || input.fixed_values;
}

bool has_field(const DP_Quantity* fields,
               uint64_t count,
               std::string_view name,
               int32_t dtype,
               std::string_view unit,
               std::initializer_list<std::string_view> axes) {
  return std::any_of(fields, fields + count, [&](const DP_Quantity& field) {
    return name == field.name && dtype == field.dtype && field.unit &&
           unit == field.unit && axes.size() == field.rank &&
           std::equal(axes.begin(), axes.end(), field.axes);
  });
}

const DP_EntryInfo& select_entry(const DP_ProgramInfo& info, int64_t atoms) {
  for (uint64_t i = 0; i < info.entry_count; ++i) {
    const auto& entry = info.entries[i];
    if (entry.boundary != DP_PERIODIC || entry.device_kind != DP_CPU ||
        entry.layout != DP_PADDED || entry.frame_min > 1 ||
        entry.frame_count > 1 || entry.atom_min > atoms ||
        (entry.atom_count && entry.atom_count != atoms)) {
      continue;
    }
    const auto inputs = entry.inputs;
    const auto outputs = entry.outputs;
    const auto n = entry.output_count;
    if (std::all_of(inputs, inputs + entry.input_count, accepts_input) &&
        has_field(outputs, n, "energy", DP_FLOAT64, "eV", {}) &&
        has_field(outputs, n, "force", DP_FLOAT64, "eV/Å", {"atom", "xyz"}) &&
        has_field(outputs, n, "virial", DP_FLOAT64, "eV", {"xyz", "xyz"})) {
      return entry;
    }
  }
  throw std::invalid_argument(
      "Expected a periodic CPU entry for " + std::to_string(atoms) +
      " atoms with double precision energy, force and virial and no "
      "required inputs beyond positions, atom types and cell.");
}

// The input file specifies the model. Consume the optional initialization
// payload in bounded chunks to preserve the framing of the next request.
void receive_init(const Socket& socket, bool verbose) {
  int32_t replica, remaining;
  socket.read_exact(&replica, sizeof(replica));
  socket.read_exact(&remaining, sizeof(remaining));
  if (remaining < 0) {
    throw std::invalid_argument("INIT payload length must be nonnegative.");
  }
  char buffer[2048];
  while (remaining > 0) {
    const auto chunk =
        std::min(remaining, static_cast<int32_t>(sizeof(buffer)));
    socket.read_exact(buffer, chunk);
    if (verbose) {
      std::cout.write(buffer, chunk);
    }
    remaining -= chunk;
  }
  if (verbose) {
    std::cout << std::endl;
  }
}

void read_frame(const Socket& socket,
                std::vector<double>& positions,
                std::array<double, 9>& cell) {
  double h[9], inverse[9];
  socket.read_exact(h, sizeof(h));
  socket.read_exact(inverse, sizeof(inverse));
  cell = ipi::transpose_and_scale(h, ipi::angstrom_per_bohr);
  int32_t count;
  socket.read_exact(&count, sizeof(count));
  const auto atoms = static_cast<int32_t>(positions.size() / 3);
  if (count != atoms) {
    throw std::invalid_argument("POSDATA atom count " + std::to_string(count) +
                                " does not match configured atom count " +
                                std::to_string(atoms) + ".");
  }
  socket.read_exact(positions.data(), positions.size() * sizeof(double));
  for (auto& value : positions) {
    value *= ipi::angstrom_per_bohr;
  }
}

// i-PI has no representation for missing force rows or partial results.
const double* values(const deepmd::Result& result,
                     const char* name,
                     size_t rows) {
  const auto output = result.get_output(name);
  if (output.values.layout.strides || output.row_map ||
      (output.valid && output.valid->layout.strides)) {
    throw std::runtime_error(
        std::string("Expected contiguous frame order for ") + name + ".");
  }
  if (output.valid) {
    const auto* mask = static_cast<const bool*>(output.valid->data);
    if (std::find(mask, mask + rows, false) != mask + rows) {
      throw std::runtime_error(std::string("Missing values in ") + name + ".");
    }
  }
  return static_cast<const double*>(output.values.data);
}

void serve(const Socket& socket,
           deepmd::Session& session,
           const std::vector<int64_t>& types,
           bool verbose) {
  const auto atoms = static_cast<int32_t>(types.size());
  std::vector<double> positions(3 * types.size());
  std::array<double, 9> cell;
  constexpr DP_Device cpu{DP_CPU, 0};
  const int64_t position_shape[] = {1, atoms, 3};
  const int64_t type_shape[] = {atoms};
  const int64_t pbc_shape[] = {3};
  const int64_t box_shape[] = {1, 3, 3};
  const bool periodic[] = {true, true, true};
  const DP_View coords{positions.data(),
                       {cpu, DP_FLOAT64, 3, position_shape, nullptr,
                        positions.size() * sizeof(double)}};
  const DP_View box{cell.data(),
                    {cpu, DP_FLOAT64, 3, box_shape, nullptr, sizeof(cell)}};
  const DP_OutputRequest outputs[] = {{"energy", nullptr, nullptr},
                                      {"force", nullptr, nullptr},
                                      {"virial", nullptr, nullptr}};
  DP_Call call{};
  call.frames.positions = &coords;
  call.frames.cell = &box;
  call.frames.atom_types = {
      types.data(),
      {cpu, DP_INT64, 1, type_shape, nullptr, types.size() * sizeof(int64_t)}};
  call.frames.pbc = {periodic,
                     {cpu, DP_BOOL, 1, pbc_shape, nullptr, sizeof(periodic)}};
  call.outputs = outputs;
  call.output_count = std::size(outputs);

  std::string reply;
  while (true) {
    char header[header_size];
    socket.read_exact(header, sizeof(header));
    std::string request(header, sizeof(header));
    request.erase(request.find_last_not_of(' ') + 1);
    if (verbose) {
      std::cout << "# get header " << request << std::endl;
    }
    if (request == "STATUS") {
      socket.write_all(reply.empty() ? "READY       " : "HAVEDATA    ",
                       header_size);
    } else if (!reply.empty() && (request == "INIT" || request == "POSDATA")) {
      throw std::invalid_argument(
          "Retrieve pending forces with GETFORCE before sending " + request +
          ".");
    } else if (request == "INIT") {
      receive_init(socket, verbose);
    } else if (request == "POSDATA") {
      read_frame(socket, positions, cell);
      const auto result = session.evaluate(call);
      const double energy = values(result, "energy", 1)[0];
      if (verbose) {
        std::cout << "# energy in eV: " << std::scientific
                  << std::setprecision(10) << energy << std::endl;
      }
      ipi::encode_forces(reply, atoms, energy, values(result, "force", atoms),
                         values(result, "virial", 1));
    } else if (request == "GETFORCE") {
      if (reply.empty()) {
        throw std::invalid_argument("GETFORCE requires pending POSDATA.");
      }
      socket.write_all(reply.data(), reply.size());
      reply.clear();
    } else if (request == "EXIT") {
      return;
    } else {
      throw std::invalid_argument("Unexpected header '" + request + "'.");
    }
  }
}

void run(const json& config) {
  const auto host = config.at("host").get<std::string>();
  const uint16_t port =
      config.at("use_unix").get<bool>() ? 0 : tcp_port(config.at("port"));
  const bool verbose = config.value("verbose", false);
  const auto mapping = read_type_map(config);
  const auto types = read_atom_types(config.at("coord_file"), mapping);
  const deepmd::Program program(config.at("graph_file").get<std::string>());
  const auto& info = program.describe();
  for (const auto& [name, index] : mapping) {
    if (static_cast<uint64_t>(index) >= info.type_count) {
      throw std::invalid_argument("atom_type['" + name +
                                  "'] = " + std::to_string(index) +
                                  " is outside the model type range [0, " +
                                  std::to_string(info.type_count) + ").");
    }
  }
  const auto& entry = select_entry(info, types.size());
  deepmd::Session session(program, entry.entry_id, {entry.device_kind, 0});
  serve(Socket(host, port), session, types, verbose);
  session.close();
}
}  // namespace

int main(int argc, char* argv[]) {
  if (argc == 1) {
    std::cout << "Usage: " << argv[0] << " input.json\n";
    return 0;
  }
  // A disconnected peer must reach the same diagnostic as other I/O errors.
  std::signal(SIGPIPE, SIG_IGN);
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "dp_ipi: cannot open file " << argv[1] << '\n';
    return 1;
  }
  try {
    run(json::parse(input));
  } catch (const std::exception& error) {
    std::cerr << "dp_ipi: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
