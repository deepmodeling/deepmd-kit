// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <json.hpp>
#include <string>
#include <vector>

#include "errors.h"

namespace deepmd::runtime {

using ArchiveReader = caffe2::serialize::PyTorchStreamReader;

// PyTorchStreamReader resolves records relative to the archive root. Only
// deployment metadata and the requested nested programs enter host memory.
inline nlohmann::json read_metadata(ArchiveReader& archive) {
  const auto [data, size] = archive.getRecord("extra/metadata.json");
  if (!size) {
    throw deepmd_exception("Empty .pt2 record 'extra/metadata.json'.");
  }
  const auto* begin = static_cast<const char*>(data.get());
  return nlohmann::json::parse(begin, begin + size);
}

// AOTInductor takes a path. Keep the extracted program alive with its loader
// and bound the staging buffer independently of the size of the model.
class TempFile {
 public:
  TempFile(ArchiveReader& archive, const std::string& name)
      : file_(c10::make_tempfile("deepmd-pt2-")) {
    const auto entry = "data/deepmd/" + name;
    const auto size = archive.getRecordSize(entry);
    if (!size) {
      throw deepmd_exception("Empty nested .pt2 program: " + entry);
    }
    std::vector<char> buffer(std::min<std::size_t>(size, 1 << 20));
    auto chunks = archive.createChunkReaderIter(entry, size, buffer.size());
    std::size_t remaining = size;
    while (remaining) {
      const auto count = chunks.next(buffer.data());
      if (!count || count > remaining) {
        throw deepmd_exception("Incomplete nested .pt2 program: " + entry);
      }
      write_chunk(buffer.data(), count);
      remaining -= count;
    }
  }

  const std::string& path() const { return file_.name; }

 private:
  c10::TempFile file_;

  void write_chunk(const char* data, std::size_t size) const {
    while (size) {
      const auto written = ::write(file_.fd, data, size);
      if (written < 0 && errno == EINTR) {
        continue;
      }
      if (written <= 0) {
        throw deepmd_exception("Failed to write nested .pt2 program to " +
                               file_.name);
      }
      data += written;
      size -= written;
    }
  }
};

}  // namespace deepmd::runtime
