// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <memory>
#include <optional>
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

// AOTInductor reopens its input by name. Pin the file used by the metadata
// reader so that an atomic replacement cannot change the compiled program.
class PackageFile {
 public:
  explicit PackageFile(const std::string& source) {
    file_.reset(std::fopen(source.c_str(), "rb"));
    if (!file_) {
      throw deepmd_exception("Cannot open .pt2 package: " + source);
    }
#if defined(__linux__)
    // Opening a procfs descriptor creates an independent read position.
    descriptor_ = "/proc/self/fd/" + std::to_string(::fileno(file_.get()));
    std::error_code error;
    if (std::filesystem::is_regular_file(descriptor_, error)) {
      return;
    }
#endif
    auto out = stage();
    std::vector<char> buffer(kChunkSize);
    while (const auto count =
               std::fread(buffer.data(), 1, buffer.size(), file_.get())) {
      out.write(buffer.data(), count);
    }
    if (std::ferror(file_.get())) {
      throw deepmd_exception("Cannot read .pt2 package: " + source);
    }
    out.close();
    file_.reset();
  }

  PackageFile(ArchiveReader& archive, const std::string& name) {
    const auto entry = "data/deepmd/" + name;
    const auto size = archive.getRecordSize(entry);
    if (!size) {
      throw deepmd_exception("Empty nested .pt2 program: " + entry);
    }
    auto out = stage();
    std::vector<char> buffer(std::min(size, kChunkSize));
    auto chunks = archive.createChunkReaderIter(entry, size, buffer.size());
    std::size_t remaining = size;
    while (remaining) {
      const auto count = chunks.next(buffer.data());
      if (!count || count > remaining) {
        throw deepmd_exception("Incomplete nested .pt2 program: " + entry);
      }
      out.write(buffer.data(), count);
      remaining -= count;
    }
    out.close();
  }

  const std::string& path() const {
    return local_ ? local_->path : descriptor_;
  }

 private:
  // The private directory owns the path during extraction, including
  // failure. Close the binary stream before the loader opens it on Windows.
  struct LocalFile {
    c10::TempDir dir = c10::make_tempdir("deepmd-pt2-");
    std::string path;

    LocalFile() {
      // A deferred load or cleanup may run from another working directory.
      const auto root = std::filesystem::absolute(dir.name);
      dir.name = root.string();
      path = (root / "model.pt2").string();
    }

    ~LocalFile() { std::remove(path.c_str()); }
  };

  std::ofstream stage() {
    std::ofstream out(local_.emplace().path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    return out;
  }

  static constexpr std::size_t kChunkSize = 1 << 20;
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file_{nullptr, std::fclose};
  std::string descriptor_;
  std::optional<LocalFile> local_;
};

}  // namespace deepmd::runtime
