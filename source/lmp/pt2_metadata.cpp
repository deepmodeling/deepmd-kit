// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pt2_metadata.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <vector>

#if __has_include("json.h")
#include "json.h"
#else
#include "deepmd_json.h"
namespace LAMMPS_NS {
using json = nlohmann::json;
}
#endif

namespace LAMMPS_NS {
namespace {
// The archive reader visits the central directory without loading model
// weights.
uint64_t zip_uint(const std::string& bytes, size_t offset, size_t width) {
  uint64_t value = 0;
  for (size_t i = 0; i < width; ++i) {
    value |= uint64_t(static_cast<unsigned char>(bytes[offset + i])) << (8 * i);
  }
  return value;
}

// RFC 1951 packs integer fields least-significant bit first, while canonical
// Huffman codes are read from their most significant bit.
struct DeflateBits {
  const std::string& data;
  size_t pos = 0;
  bool valid = true;

  unsigned take(unsigned n) {
    if (n > data.size() * 8 - pos) {
      valid = false;
      return 0;
    }
    unsigned value = 0;
    for (unsigned i = 0; i < n; ++i, ++pos) {
      value |= ((static_cast<unsigned char>(data[pos / 8]) >> (pos % 8)) & 1u)
               << i;
    }
    return value;
  }
};

struct DeflateCodes {
  int counts[16]{}, first[16]{}, offset[16]{}, symbols[288]{};

  bool build(const unsigned* lengths, int size, bool allow_single = true) {
    for (int i = 0; i < size; ++i) {
      ++counts[lengths[i]];
    }
    int used = 0, code = 0, next[16]{};
    for (int n = 1; n <= 15; ++n) {
      next[n] = offset[n] = used;
      first[n] = code;
      used += counts[n];
      code += counts[n];
      if (code > (1 << n)) {
        return false;
      }
      code *= 2;
    }
    for (int i = 0; i < size; ++i) {
      if (lengths[i]) {
        symbols[next[lengths[i]]++] = i;
      }
    }
    return code == (1 << 16) ||
           (allow_single && (used == 0 || (used == 1 && counts[1])));
  }

  int decode(DeflateBits& bits) const {
    unsigned code = 0;
    for (int n = 1; n <= 15 && bits.valid; ++n) {
      code = 2 * code + bits.take(1);
      const unsigned index = code - first[n];
      if (index < static_cast<unsigned>(counts[n])) {
        return symbols[offset[n] + index];
      }
    }
    return -1;
  }
};

bool inflate_raw(const std::string& data, size_t expected, std::string& out) {
  DeflateBits bits{data};
  out.clear();
  out.reserve(expected);
  bool last;
  do {
    last = bits.take(1);
    const unsigned kind = bits.take(2);
    if (!bits.valid || kind == 3) {
      return false;
    }
    if (kind == 0) {
      bits.pos = (bits.pos + 7) / 8 * 8;
      const unsigned n = bits.take(16);
      if (bits.take(16) != (n ^ 65535u) || !bits.valid ||
          n > expected - out.size() || n > data.size() - bits.pos / 8) {
        return false;
      }
      out.append(data, bits.pos / 8, n);
      bits.pos += 8 * n;
      continue;
    }

    unsigned lengths[320]{};
    int nl = 288, nd = 32;
    if (kind == 1) {
      std::fill_n(lengths, 144, 8);
      std::fill_n(lengths + 144, 112, 9);
      std::fill_n(lengths + 256, 24, 7);
      std::fill_n(lengths + 280, 8, 8);
      std::fill_n(lengths + 288, 32, 5);
    } else {
      nl = 257 + bits.take(5);
      nd = 1 + bits.take(5);
      const int nc = 4 + bits.take(4);
      if (nl > 286 || nd > 32) {
        return false;
      }
      constexpr int order[] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                               11, 4,  12, 3, 13, 2, 14, 1, 15};
      unsigned code_lengths[19]{};
      for (int i = 0; i < nc; ++i) {
        code_lengths[order[i]] = bits.take(3);
      }
      DeflateCodes meta;
      if (!meta.build(code_lengths, 19, false)) {
        return false;
      }
      for (int i = 0; i < nl + nd;) {
        const int sym = meta.decode(bits);
        if (sym < 0 || (sym == 16 && !i)) {
          return false;
        }
        if (sym < 16) {
          lengths[i++] = sym;
        } else {
          const unsigned length = sym == 16 ? lengths[i - 1] : 0;
          const int repeat =
              sym == 18 ? 11 + bits.take(7) : 3 + bits.take(sym - 14);
          if (repeat > nl + nd - i) {
            return false;
          }
          std::fill_n(lengths + i, repeat, length);
          i += repeat;
        }
      }
    }
    DeflateCodes literal, distance;
    if (!lengths[256] || !literal.build(lengths, nl) ||
        !distance.build(lengths + nl, nd)) {
      return false;
    }
    for (;;) {
      const int sym = literal.decode(bits);
      if (!bits.valid || sym < 0 || sym > 285) {
        return false;
      }
      if (sym == 256) {
        break;
      }
      if (sym < 256) {
        if (out.size() == expected) {
          return false;
        }
        out.push_back(static_cast<char>(sym));
        continue;
      }
      constexpr int base[] = {3,  4,  5,  6,   7,   8,   9,   10,  11, 13,
                              15, 17, 19, 23,  27,  31,  35,  43,  51, 59,
                              67, 83, 99, 115, 131, 163, 195, 227, 258};
      const int j = sym - 257;
      const unsigned length =
          base[j] + bits.take(j == 28 ? 0 : std::max(0, j / 4 - 1));
      const int ds = distance.decode(bits);
      if (ds < 0 || ds > 29) {
        return false;
      }
      const int extra = std::max(0, ds / 2 - 1);
      const unsigned back =
          (ds < 2 ? ds + 1 : 1 + ((2 + (ds % 2)) << extra)) + bits.take(extra);
      if (!bits.valid || back > out.size() || length > expected - out.size()) {
        return false;
      }
      for (unsigned i = 0; i < length; ++i) {
        out.push_back(out[out.size() - back]);
      }
    }
  } while (!last);
  return out.size() == expected && (bits.pos + 7) / 8 == data.size();
}

enum class Part { Metadata, Definition };

template <typename Visit>
bool visit_pt2_json(const std::string& path,
                    bool include_definition,
                    Visit visit) {
  constexpr uint64_t cap = 1u << 20;
  bool found = false, complete = true;
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() < 22) {
    return false;
  }
  const uint64_t size = file.tellg();
  auto read = [&](uint64_t pos, size_t count) -> std::string {
    if (pos > size || count > size - pos) {
      return {};
    }
    std::string bytes(count, '\0');
    file.seekg(pos);
    return file.read(bytes.data(), count) ? bytes : std::string{};
  };
  uint64_t end = size - 22;
  auto footer = read(end, 22);
  if (footer.size() != 22) {
    return false;
  }
  if (zip_uint(footer, 0, 4) != 0x06054b50 || zip_uint(footer, 20, 2) != 0) {
    const auto tail = read(size - std::min<uint64_t>(size, 65557),
                           std::min<uint64_t>(size, 65557));
    size_t i = tail.size();
    do {
      if (!i) {
        return false;
      }
      i = tail.rfind("PK\x05\x06", i - 1);
      if (i == std::string::npos) {
        return false;
      }
    } while (tail.size() - i < 22 ||
             zip_uint(tail, i + 20, 2) != tail.size() - i - 22);
    footer = tail.substr(i, 22);
    end = size - tail.size() + i;
  }
  uint64_t count = zip_uint(footer, 10, 2), pos = zip_uint(footer, 16, 4);
  uint64_t directory_size = zip_uint(footer, 12, 4);
  if (zip_uint(footer, 4, 2) || zip_uint(footer, 6, 2) ||
      zip_uint(footer, 8, 2) != count) {
    return false;
  }
  const auto locator = end >= 20 ? read(end - 20, 20) : std::string{};
  if (locator.size() == 20 && zip_uint(locator, 0, 4) == 0x07064b50) {
    const auto record_pos = zip_uint(locator, 8, 8);
    if (zip_uint(locator, 4, 4) || zip_uint(locator, 16, 4) != 1 ||
        record_pos > end - 20 || end - 20 - record_pos < 56) {
      return false;
    }
    const auto record = read(record_pos, 56);
    if (record.size() != 56 || zip_uint(record, 0, 4) != 0x06064b50) {
      return false;
    }
    count = zip_uint(record, 32, 8);
    if (zip_uint(record, 16, 4) || zip_uint(record, 20, 4) ||
        zip_uint(record, 24, 8) != count) {
      return false;
    }
    directory_size = zip_uint(record, 40, 8);
    pos = zip_uint(record, 48, 8);
    end = record_pos;
  }
  if (pos > end || directory_size > end - pos) {
    return false;
  }
  const uint64_t directory_start = pos, limit = pos + directory_size;
  for (uint64_t i = 0; i < count; ++i) {
    if (limit - pos < 46) {
      return false;
    }
    const auto entry = read(pos, 46);
    if (entry.size() != 46 || zip_uint(entry, 0, 4) != 0x02014b50) {
      return false;
    }
    const size_t namesz = zip_uint(entry, 28, 2),
                 extrasz = zip_uint(entry, 30, 2);
    const size_t entry_size = 46 + namesz + extrasz + zip_uint(entry, 32, 2);
    if (entry_size > limit - pos) {
      return false;
    }
    const auto name = read(pos + 46, namesz);
    if (name.size() != namesz) {
      return false;
    }
    const uint64_t extra_pos = pos + 46 + namesz;
    pos = extra_pos + extrasz + zip_uint(entry, 32, 2);
    auto ends = [&](const std::string& suffix) {
      if (name.size() < suffix.size()) {
        return false;
      }
      const auto start = name.size() - suffix.size();
      return (!start || name[start - 1] == '/') &&
             name.compare(start, suffix.size(), suffix) == 0;
    };
    Part part;
    if (ends("extra/metadata.json")) {
      part = Part::Metadata;
    } else if (include_definition && ends("extra/model_def_script.json")) {
      part = Part::Definition;
    } else {
      continue;
    }
    const unsigned method = zip_uint(entry, 10, 2);
    if ((method != 0 && method != 8) || (zip_uint(entry, 8, 2) & 1)) {
      complete = false;
      continue;
    }
    uint64_t fields[] = {zip_uint(entry, 24, 4), zip_uint(entry, 20, 4),
                         zip_uint(entry, 42, 4)};
    const auto extra = read(extra_pos, extrasz);
    for (size_t j = 0; j + 4 <= extra.size();) {
      const size_t next = j + 4 + zip_uint(extra, j + 2, 2);
      if (next > extra.size()) {
        return false;
      }
      if (zip_uint(extra, j, 2) == 1) {
        size_t k = j + 4;
        for (auto& field : fields) {
          if (field != UINT32_MAX) {
            continue;
          }
          if (next - k < 8) {
            return false;
          }
          field = zip_uint(extra, k, 8);
          k += 8;
        }
        break;
      }
      j = next;
    }
    if (fields[0] > cap || fields[1] > cap ||
        (method == 0 && fields[0] != fields[1]) ||
        fields[2] > directory_start || directory_start - fields[2] < 30) {
      complete = false;
      continue;
    }
    const auto local = read(fields[2], 30);
    if (local.size() != 30 || zip_uint(local, 0, 4) != 0x04034b50 ||
        zip_uint(local, 8, 2) != method || zip_uint(local, 26, 2) != namesz ||
        read(fields[2] + 30, namesz) != name) {
      complete = false;
      continue;
    }
    const auto local_flags = zip_uint(local, 6, 2),
               cd_flags = zip_uint(entry, 8, 2);
    const auto local_crc = zip_uint(local, 14, 4),
               cd_crc = zip_uint(entry, 16, 4);
    const size_t local_extra_size = zip_uint(local, 28, 2);
    const uint64_t extra_start = fields[2] + 30 + namesz;
    const uint64_t payload = extra_start + local_extra_size;
    if ((local_flags & 1) || ((local_flags ^ cd_flags) & 8) ||
        payload > directory_start || fields[1] > directory_start - payload) {
      return false;
    }
    if (local_flags & 8) {
      if (local_crc && local_crc != cd_crc) {
        return false;
      }
    } else {
      if (local_crc != cd_crc) {
        return false;
      }
      uint64_t sizes[] = {zip_uint(local, 22, 4), zip_uint(local, 18, 4)};
      if (sizes[0] == UINT32_MAX || sizes[1] == UINT32_MAX) {
        const auto local_extra = read(extra_start, local_extra_size);
        if (local_extra.size() != local_extra_size) {
          return false;
        }
        for (size_t j = 0; j < local_extra.size();) {
          if (local_extra.size() - j < 4) {
            return false;
          }
          const size_t end = j + 4 + zip_uint(local_extra, j + 2, 2);
          if (end > local_extra.size()) {
            return false;
          }
          if (zip_uint(local_extra, j, 2) == 1) {
            size_t k = j + 4;
            for (auto& size : sizes) {
              if (size != UINT32_MAX) {
                continue;
              }
              if (end - k < 8) {
                return false;
              }
              size = zip_uint(local_extra, k, 8);
              k += 8;
            }
          }
          j = end;
        }
      }
      if (sizes[0] != fields[0] || sizes[1] != fields[1]) {
        return false;
      }
    }
    auto data = read(payload, fields[1]);
    std::string decoded;
    if (data.size() != fields[1] ||
        (method == 8 && !inflate_raw(data, fields[0], decoded))) {
      complete = false;
      continue;
    }
    if (method == 8) {
      data.swap(decoded);
    }
    uint32_t crc = UINT32_MAX;
    for (unsigned char byte : data) {
      crc ^= byte;
      for (int bit = 0; bit < 8; ++bit) {
        crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
      }
    }
    if (~crc != zip_uint(entry, 16, 4)) {
      complete = false;
      continue;
    }
    const auto node = json::parse(data, nullptr, false);
    if (node.is_discarded()) {
      complete = false;
    } else {
      found = true;
      if (!visit(part, node)) {
        return false;
      }
    }
  }
  return found && complete && pos == limit;
}

void field_precision(const json& root, bool metadata, double& eps) {
  std::vector<const json*> pending{&root};
  while (!pending.empty()) {
    const json& node = *pending.back();
    pending.pop_back();
    if (!node.is_structured()) {
      continue;
    }
    for (auto it = node.begin(); it != node.end(); ++it) {
      const auto& value = it.value();
      if (value.is_structured()) {
        pending.push_back(&value);
      }
      if (!node.is_object()) {
        continue;
      }
      const auto& key = it.key();
      if ((metadata && key == "lower_input_kind" && value == "dpa_canonical") ||
          (!metadata && key == "use_amp" && value == true)) {
        eps = std::max(eps, double(FLT_EPSILON));
      }
      if ((metadata && key == "graph_edge_dtype") ||
          (!metadata && key == "precision")) {
        if (value == "float32" ||
            (!metadata && (value == "float" || value == "single"))) {
          eps = std::max(eps, double(FLT_EPSILON));
        }
        if (value == "float16" || (!metadata && value == "half")) {
          eps = std::max(eps, 0x1p-10);
        }
        if (value == "bfloat16") {
          eps = std::max(eps, 0x1p-7);
        }
      }
    }
  }
}

}  // namespace

std::vector<double> pt2_virtual_scale(const std::string& path) {
  std::vector<double> scale;
  const bool complete =
      visit_pt2_json(path, false, [&](Part, const json& node) {
        const auto values = node.find("virtual_scale");
        if (!scale.empty() || values == node.end() || !values->is_array()) {
          return false;
        }
        for (const auto& value : *values) {
          if (!value.is_number()) {
            return false;
          }
          scale.push_back(value.get<double>());
        }
        return !scale.empty();
      });
  return complete ? scale : std::vector<double>{};
}

PrecisionProbe detect_pt2_field_eps(const std::string& path) {
  PrecisionProbe probe;
  probe.resolved = visit_pt2_json(path, true, [&](Part part, const json& node) {
    field_precision(node, part == Part::Metadata, probe.eps);
    return true;
  });
  return probe;
}

#ifdef LMP_KOKKOS
SlabProfile detect_canonical_slab(const std::string& path) {
  SlabProfile profile;
  const bool complete =
      visit_pt2_json(path, false, [&](Part, const json& node) {
        // The C API reports the graph layout and halo requirements. The
        // archive also declares replica support and a full-frame count slot.
        const auto enabled = [&](const char* name) {
          const auto flag = node.find(name);
          return flag != node.end() && flag->is_boolean() && flag->get<bool>();
        };
        const auto slab = node.find("canonical_slab");
        if (profile.hops || slab == node.end() || !slab->is_object() ||
            !enabled("graph_replicated_domain") ||
            !enabled("graph_reads_n_global")) {
          return false;
        }
        auto extent = [&](const char* name) -> std::int64_t {
          const auto value = slab->find(name);
          if (value == slab->end() || !value->is_number_unsigned() ||
              value->get<std::uint64_t>() > INT64_MAX) {
            return -1;
          }
          return value->get<std::int64_t>();
        };
        const auto hops = extent("hops");
        const auto nodes = extent("node_bytes");
        const auto fixed = extent("fixed_bytes");
        if (hops <= 0 || hops > INT_MAX || nodes <= 0 || fixed < 0) {
          return false;
        }
        profile = {static_cast<int>(hops), nodes, fixed};
        return true;
      });
  return complete ? profile : SlabProfile{};
}
#endif

}  // namespace LAMMPS_NS
