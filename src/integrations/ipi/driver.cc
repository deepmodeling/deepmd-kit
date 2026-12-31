// SPDX-License-Identifier: LGPL-3.0-or-later
#include <algorithm>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <json.hpp>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef DP_USE_CXX_API
#include <deepmd/DeepPot.h>
using deepmd::DeepPot;
#else
#include <deepmd/deepmd.hpp>
using deepmd::hpp::DeepPot;
#endif

#include "sockets.h"

namespace {
using json = nlohmann::json;
using TypeMap = std::map<std::string, int>;

constexpr double angstrom_per_bohr = 0.52917721;
constexpr double ev_per_hartree = 27.21138602;
constexpr int header_size = 12;
static_assert(sizeof(double) == 8, "i-PI requires 64-bit floating-point data.");

int read_port(const json& port, bool use_unix) {
  if (!port.is_number_integer()) {
    throw std::invalid_argument("port = " + port.dump() +
                                " must be an integer.");
  }
  if (use_unix) {
    return 0;
  }
  if (port < 1 || port > 65535) {
    throw std::invalid_argument("TCP port = " + port.dump() +
                                " must be in [1, 65535].");
  }
  return port.get<int>();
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
std::vector<int> read_atom_types(const std::string& file,
                                 const TypeMap& mapping) {
  std::ifstream xyz(file);
  if (!xyz) {
    throw std::runtime_error("cannot open file " + file);
  }
  // The socket library takes a signed byte count for the 3N coordinates.
  constexpr int64_t max_atoms =
      std::numeric_limits<int>::max() / (3 * sizeof(double));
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
  std::vector<int> types;
  types.reserve(count);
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

template <typename T>
void receive(int socket, T* data, int count = 1) {
  readbuffer_(&socket, reinterpret_cast<char*>(data), count * sizeof(T));
}

template <typename T>
void transmit(int socket, const T* data, int count = 1) {
  writebuffer_(&socket, reinterpret_cast<const char*>(data), count * sizeof(T));
}

// The input file specifies the model. Consume the optional initialization
// payload in bounded chunks to preserve the framing of the next request.
void receive_init(int socket, bool verbose) {
  int32_t replica, remaining;
  receive(socket, &replica);
  receive(socket, &remaining);
  if (remaining < 0) {
    throw std::invalid_argument("INIT payload length must be nonnegative.");
  }
  char buffer[2048];
  while (remaining > 0) {
    const auto chunk =
        std::min(remaining, static_cast<int32_t>(sizeof(buffer)));
    receive(socket, buffer, chunk);
    if (verbose) {
      std::cout.write(buffer, chunk);
    }
    remaining -= chunk;
  }
  if (verbose) {
    std::cout << std::endl;
  }
}

// i-PI transmits the cell and virial in column-major order.
void transpose_and_scale(double* out, const double* in, double scale) {
  for (int i = 0; i < 9; ++i) {
    out[i] = in[(i % 3) * 3 + i / 3] * scale;
  }
}

void run(const json& config) {
  const auto host = config.at("host").get<std::string>();
  const bool use_unix = config.at("use_unix");
  int port = read_port(config.at("port"), use_unix);
  const bool verbose = config.at("verbose");
  const auto mapping = read_type_map(config);
  const auto types = read_atom_types(config.at("coord_file"), mapping);
  const int32_t natoms = types.size();
  DeepPot potential(config.at("graph_file").get<std::string>());
  const int ntypes = potential.numb_types();
  for (const auto& entry : mapping) {
    if (entry.second >= ntypes) {
      throw std::invalid_argument("atom_type['" + entry.first +
                                  "'] = " + std::to_string(entry.second) +
                                  " is outside the model type range [0, " +
                                  std::to_string(ntypes) + ").");
    }
  }
  int inet = !use_unix;
  int socket;
  open_socket_(&socket, &inet, &port, host.c_str());

  bool has_data = false;
  double energy;
  std::vector<double> coord(3 * natoms), cell(9), force, virial;
  while (true) {
    char header[header_size];
    receive(socket, header, header_size);
    std::string request(header, header_size);
    request.erase(request.find_last_not_of(' ') + 1);
    if (verbose) {
      std::cout << "# get header " << request << std::endl;
    }
    if (request == "STATUS") {
      transmit(socket, has_data ? "HAVEDATA    " : "READY       ", header_size);
    } else if (has_data && (request == "INIT" || request == "POSDATA")) {
      throw std::invalid_argument(
          "Retrieve pending forces with GETFORCE before sending " + request +
          ".");
    } else if (request == "INIT") {
      receive_init(socket, verbose);
    } else if (request == "POSDATA") {
      double h[9], inverse[9];
      receive(socket, h, 9);
      receive(socket, inverse, 9);
      transpose_and_scale(cell.data(), h, angstrom_per_bohr);
      int32_t count;
      receive(socket, &count);
      if (count != natoms) {
        throw std::invalid_argument("POSDATA atom count " +
                                    std::to_string(count) +
                                    " does not match configured atom count " +
                                    std::to_string(natoms) + ".");
      }
      receive(socket, coord.data(), 3 * natoms);
      for (auto& value : coord) {
        value *= angstrom_per_bohr;
      }
      potential.compute(energy, force, virial, coord, types, cell);
      has_data = true;
    } else if (request == "GETFORCE") {
      if (!has_data) {
        throw std::invalid_argument("GETFORCE requires pending POSDATA.");
      }
      if (verbose) {
        std::cout << "# energy in eV: " << std::scientific
                  << std::setprecision(10) << energy << std::endl;
      }
      const double hartree = energy / ev_per_hartree;
      for (auto& value : force) {
        value *= angstrom_per_bohr / ev_per_hartree;
      }
      double tensor[9];
      transpose_and_scale(tensor, virial.data(), 1.0 / ev_per_hartree);
      transmit(socket, "FORCEREADY  ", header_size);
      transmit(socket, &hartree);
      transmit(socket, &natoms);
      transmit(socket, force.data(), 3 * natoms);
      transmit(socket, tensor, 9);
      constexpr int32_t extra_size = 7;
      transmit(socket, &extra_size);
      transmit(socket, "nothing", extra_size);
      has_data = false;
    } else if (request == "EXIT") {
      return;
    } else {
      throw std::invalid_argument("Unexpected header '" + request + "'.");
    }
  }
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
