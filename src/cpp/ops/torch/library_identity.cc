// SPDX-License-Identifier: LGPL-3.0-or-later
#include <fcntl.h>
#include <link.h>
#include <unistd.h>

#include <cstring>

extern "C" const ElfW(Ehdr) __ehdr_start __attribute__((visibility("hidden")));

namespace {

// --build-id=sha1 places a 20-byte identifier in a GNU ELF note.
struct BuildId {
  ElfW(Nhdr) header;
  char owner[4];
  unsigned char id[20];
};

}  // namespace

// PyTorch registers schemas in static constructors, before dlopen returns.
// Compare the loaded image with the other installation without executing it.
// Stripping the wheel leaves the allocated note at its original file offset.
extern "C" int deepmd_pt_same_build(const char* path) noexcept {
  const auto* base = reinterpret_cast<const char*>(&__ehdr_start);
  const auto* segments =
      reinterpret_cast<const ElfW(Phdr)*>(base + __ehdr_start.e_phoff);
  for (int i = 0; i < __ehdr_start.e_phnum; ++i) {
    const auto& segment = segments[i];
    if (segment.p_type != PT_NOTE) {
      continue;
    }
    const char* notes = base + segment.p_vaddr;
    for (size_t offset = 0; offset + sizeof(BuildId) <= segment.p_filesz;) {
      const auto* note = reinterpret_cast<const BuildId*>(notes + offset);
      if (note->header.n_type == NT_GNU_BUILD_ID &&
          note->header.n_namesz == sizeof(note->owner) &&
          note->header.n_descsz == sizeof(note->id) &&
          std::memcmp(note->owner, "GNU", sizeof(note->owner)) == 0) {
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
          return 0;
        }
        BuildId candidate;
        const auto n =
            pread(fd, &candidate, sizeof(candidate), segment.p_offset + offset);
        close(fd);
        return n == sizeof(candidate) &&
               std::memcmp(note, &candidate, sizeof(candidate)) == 0;
      }
      offset += sizeof(ElfW(Nhdr)) + ((note->header.n_namesz + 3) & ~3U) +
                ((note->header.n_descsz + 3) & ~3U);
    }
  }
  return 0;
}
