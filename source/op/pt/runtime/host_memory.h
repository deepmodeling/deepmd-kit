// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__linux__)
#include <unistd.h>

#include <fstream>
#include <sstream>
#include <string>
#endif

namespace deepmd {

#if defined(__linux__)
namespace host_memory {

// Mountinfo encodes whitespace and backslashes as three octal digits.
inline std::string mount_path(std::string path) {
  for (auto i = path.find('\\'); i != std::string::npos && i + 3 < path.size();
       i = path.find('\\', i + 1)) {
    const auto* end = path.data() + i + 4;
    unsigned value = 0;
    if (std::from_chars(end - 3, end, value, 8).ptr == end) {
      path.replace(i, 4, 1, static_cast<char>(value));
    }
  }
  return path;
}

// Each ancestor charges the whole subtree against its own hard limit.
// The hierarchy root may omit the controller, and "max" is unlimited.
inline std::int64_t remaining(std::int64_t bytes,
                              const std::string& mount,
                              std::string suffix) {
  if (suffix == "/") {
    suffix.clear();
  }
  for (;;) {
    const auto path = mount + suffix;
    std::int64_t limit, used;
    if (std::ifstream(path + "/memory.max") >> limit) {
      if (!(std::ifstream(path + "/memory.current") >> used) || used < 0 ||
          used >= limit) {
        return 0;
      }
      bytes = std::min(bytes, limit - used);
    }
    if (suffix.empty()) {
      return bytes;
    }
    suffix.resize(suffix.rfind('/'));
  }
}

// An absolute membership prefix takes precedence. An isolated
// namespace can report the membership relative to a delegated root.
inline std::int64_t limit_by_cgroup(std::int64_t bytes,
                                    std::istream& groups,
                                    std::istream& mounts) {
  std::string line, group;
  while (std::getline(groups, line)) {
    if (line.compare(0, 4, "0::/") != 0) {
      continue;
    }
    group = line.substr(3);
    break;
  }
  if (group.empty()) {
    return bytes;
  }
  if ((group + "/").find("/../") != std::string::npos) {
    return 0;
  }

  bool matched = false;
  std::int64_t relative = bytes;
  while (std::getline(mounts, line)) {
    if (line.find(" - cgroup2 ") == std::string::npos) {
      continue;
    }
    std::string skip, root, mount;
    std::istringstream fields(line);
    if (!(fields >> skip >> skip >> skip >> root >> mount)) {
      continue;
    }
    root = mount_path(root);
    mount = mount_path(mount);
    if (root == "/") {
      root.clear();
    }
    if (group == root || group.compare(0, root.size() + 1, root + "/") == 0) {
      matched = true;
      bytes = remaining(bytes, mount, group.substr(root.size()));
    } else if (!matched && ::access((mount + group).c_str(), F_OK) == 0) {
      relative = remaining(relative, mount, group);
    }
  }
  return matched ? bytes : relative;
}
}  // namespace host_memory
#endif

// Launchers report the number of processes sharing the same host.
// Reading these values needs no communicator or collective operation.
inline std::int64_t local_processes() {
  for (const auto* name :
       {"OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE",
        "MPI_LOCALNRANKS", "PMI_LOCAL_SIZE", "LOCAL_WORLD_SIZE",
        "SLURM_NTASKS_PER_NODE"}) {
    const auto* text = std::getenv(name);
    if (!text) {
      continue;
    }
    std::int64_t count = 0;
    const auto* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, count);
    if (parsed.ec == std::errc{} && parsed.ptr == end && count > 0) {
      return count;
    }
  }
  return 1;
}

inline std::int64_t available_host_memory(std::int64_t local_ranks) {
  std::int64_t available = 0;
#if defined(__linux__)
  const long pages = sysconf(_SC_AVPHYS_PAGES), bytes = sysconf(_SC_PAGESIZE);
  if (pages > 0 && bytes > 0) {
    available = std::int64_t(pages) * bytes;
  }
  // Reclaimable file cache counts toward pageable host storage. A
  // container's remaining memory allowance can be lower than the host's.
  std::ifstream memory("/proc/meminfo");
  std::string name;
  std::int64_t kb;
  while (memory >> name >> kb) {
    if (name == "MemAvailable:") {
      available = kb * 1024;
      break;
    }
    memory.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  std::ifstream groups("/proc/self/cgroup"), mounts("/proc/self/mountinfo");
  available = groups && mounts
                  ? host_memory::limit_by_cgroup(available, groups, mounts)
                  : host_memory::remaining(available, "/sys/fs/cgroup", {});
#endif
  // A communicator can cover a subset of the launcher allocation.
  // Both counts describe the same shared pages.
  return available / std::max(local_ranks, local_processes());
}

}  // namespace deepmd
