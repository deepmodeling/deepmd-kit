// SPDX-License-Identifier: LGPL-3.0-or-later
// Backend-agnostic unit tests for deepmd::NeighborListData and the
// deepmd::convert_nlist helper.  Exercises edge cases (empty rows, empty
// nlist) that surfaced as latent libstdc++-debug-mode UB assertions in
// production code paths.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "common.h"
#ifdef BUILD_PYTORCH
#include "DeepPot.h"
#include "DeepPotPTExpt.h"
#include "DeepSpin.h"
#include "DeepSpinPTExpt.h"
#include "DeepTensor.h"
#include "NativeSpinPTExpt.h"
#include "commonPT.h"
#if BUILD_PT_EXPT
#include "../src/commonPTExpt.h"
#endif
#if defined(__linux__)
#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
extern char** environ;
#endif
#endif
#include "neighbor_list.h"

namespace deepmd {

// Build a NeighborListData with @p nloc local atoms and zero neighbors per
// atom.  Realistic under aggressive spatial partitioning where a subdomain's
// every local atom has no neighbors within cutoff.
TEST(TestNeighborListData, MakeInlistEmptyRows) {
  NeighborListData data;
  const int nloc = 4;
  data.ilist.resize(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    data.ilist[ii] = ii;
  }
  data.jlist.resize(nloc);  // every row default-constructed to empty

  // Must not trigger UB ('&vec[0]' on empty vector) under libstdc++ debug.
  InputNlist inlist;
  ASSERT_NO_THROW(data.make_inlist(inlist));

  EXPECT_EQ(inlist.inum, nloc);
  ASSERT_NE(inlist.numneigh, nullptr);
  ASSERT_NE(inlist.firstneigh, nullptr);
  for (int ii = 0; ii < nloc; ++ii) {
    EXPECT_EQ(inlist.numneigh[ii], 0);
  }
}

TEST(TestNeighborListData, MakeInlistMixedEmptyAndNonemptyRows) {
  NeighborListData data;
  data.ilist = {0, 1, 2};
  data.jlist.resize(3);
  // row 0: empty (legitimate edge case)
  data.jlist[1] = {7, 8};
  // row 2: empty
  InputNlist inlist;
  ASSERT_NO_THROW(data.make_inlist(inlist));
  EXPECT_EQ(inlist.numneigh[0], 0);
  EXPECT_EQ(inlist.numneigh[1], 2);
  EXPECT_EQ(inlist.numneigh[2], 0);
  // Only the populated row's firstneigh should be dereferenced.
  EXPECT_EQ(inlist.firstneigh[1][0], 7);
  EXPECT_EQ(inlist.firstneigh[1][1], 8);
}

// convert_nlist(jagged) must not dereference an empty row when populating
// firstneigh.
TEST(TestNeighborListData, ConvertNlistEmptyRows) {
  std::vector<std::vector<int>> input = {{}, {}, {}};  // all rows empty
  std::vector<int> ilist(input.size()), numneigh(input.size());
  std::vector<int*> firstneigh(input.size());
  InputNlist out(static_cast<int>(input.size()), ilist.data(), numneigh.data(),
                 firstneigh.data());
  ASSERT_NO_THROW(convert_nlist(out, input));
  EXPECT_EQ(out.inum, 3);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_EQ(out.numneigh[ii], 0);
    // firstneigh[ii] may be vector::data()'s sentinel or nullptr — must not
    // be dereferenced when numneigh[ii] == 0.
  }
}

// copy_from_nlist must not dereference an empty source row even when
// memcpy size is 0.  Regression test for the same UB pattern.
TEST(TestNeighborListData, CopyFromNlistEmptyRows) {
  // Build an InputNlist with all empty rows.
  const int nloc = 4;
  std::vector<int> src_ilist(nloc), src_numneigh(nloc, 0);
  std::vector<int*> src_firstneigh(nloc, nullptr);
  for (int ii = 0; ii < nloc; ++ii) {
    src_ilist[ii] = ii;
  }
  InputNlist src(nloc, src_ilist.data(), src_numneigh.data(),
                 src_firstneigh.data());
  src.mask = ~0;  // identity mask, must not be applied to absent neighbors

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_EQ(static_cast<int>(data.ilist.size()), nloc);
  EXPECT_EQ(static_cast<int>(data.jlist.size()), nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    EXPECT_TRUE(data.jlist[ii].empty());
  }
}

// copy_from_nlist with an empty source list (inum == 0) must not
// dereference '&ilist[0]' on the empty target ilist.
TEST(TestNeighborListData, CopyFromNlistInumZero) {
  InputNlist src;
  src.inum = 0;
  src.ilist = nullptr;
  src.numneigh = nullptr;
  src.firstneigh = nullptr;
  src.mask = ~0;

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_TRUE(data.ilist.empty());
  EXPECT_TRUE(data.jlist.empty());
}

// Round-trip: convert_nlist(jagged) → copy_from_nlist → make_inlist
// must preserve both empty and non-empty rows without UB.
TEST(TestNeighborListData, RoundTripWithEmptyRows) {
  std::vector<std::vector<int>> input = {{}, {3, 4}, {}, {5}};
  std::vector<int> ilist(input.size()), numneigh(input.size());
  std::vector<int*> firstneigh(input.size());
  InputNlist src(static_cast<int>(input.size()), ilist.data(), numneigh.data(),
                 firstneigh.data());
  ASSERT_NO_THROW(convert_nlist(src, input));

  NeighborListData data;
  ASSERT_NO_THROW(data.copy_from_nlist(src));
  EXPECT_EQ(static_cast<int>(data.jlist.size()), 4);
  EXPECT_TRUE(data.jlist[0].empty());
  EXPECT_EQ(data.jlist[1], (std::vector<int>{3, 4}));
  EXPECT_TRUE(data.jlist[2].empty());
  EXPECT_EQ(data.jlist[3], (std::vector<int>{5}));

  InputNlist out;
  ASSERT_NO_THROW(data.make_inlist(out));
  EXPECT_EQ(out.numneigh[0], 0);
  EXPECT_EQ(out.numneigh[1], 2);
  EXPECT_EQ(out.numneigh[2], 0);
  EXPECT_EQ(out.numneigh[3], 1);
}

#ifdef BUILD_PYTORCH
namespace {

#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
uint32_t zip_crc32(const std::string& data) {
  uint32_t crc = 0xFFFFFFFFu;
  for (unsigned char byte : data) {
    crc ^= static_cast<uint32_t>(byte);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

// Write a minimal uncompressed (STORE) ZIP archive with a single entry so
// tests can exercise NativeSpinPTExpt dispatch without prebuilt .pt2 fixtures.
void write_single_entry_zip(const std::string& path,
                            const std::string& entry_name,
                            const std::string& payload) {
  std::string out;
  auto push_u16 = [&](uint16_t v) {
    out.push_back(static_cast<char>(v & 0xFFu));
    out.push_back(static_cast<char>((v >> 8) & 0xFFu));
  };
  auto push_u32 = [&](uint32_t v) {
    out.push_back(static_cast<char>(v & 0xFFu));
    out.push_back(static_cast<char>((v >> 8) & 0xFFu));
    out.push_back(static_cast<char>((v >> 16) & 0xFFu));
    out.push_back(static_cast<char>((v >> 24) & 0xFFu));
  };

  const uint32_t crc = zip_crc32(payload);
  const uint32_t data_len = static_cast<uint32_t>(payload.size());
  const uint16_t name_len = static_cast<uint16_t>(entry_name.size());

  // Local file header
  push_u32(0x04034b50u);
  push_u16(20u);  // version needed
  push_u16(0u);   // general purpose flag
  push_u16(0u);   // compression method: STORE
  push_u16(0u);   // mod time
  push_u16(0u);   // mod date
  push_u32(crc);
  push_u32(data_len);
  push_u32(data_len);
  push_u16(name_len);
  push_u16(0u);  // extra length
  out.append(entry_name);
  out.append(payload);

  const uint32_t cd_offset = static_cast<uint32_t>(out.size());
  // Central directory file header
  push_u32(0x02014b50u);
  push_u16(20u);  // version made by
  push_u16(20u);  // version needed
  push_u16(0u);   // general purpose flag
  push_u16(0u);   // compression method: STORE
  push_u16(0u);   // mod time
  push_u16(0u);   // mod date
  push_u32(crc);
  push_u32(data_len);
  push_u32(data_len);
  push_u16(name_len);
  push_u16(0u);  // extra length
  push_u16(0u);  // comment length
  push_u16(0u);  // disk number start
  push_u16(0u);  // internal attrs
  push_u32(0u);  // external attrs
  push_u32(0u);  // local header offset
  out.append(entry_name);

  const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;
  // End of central directory record
  push_u32(0x06054b50u);
  push_u16(0u);  // this disk
  push_u16(0u);  // start disk
  push_u16(1u);  // entries on this disk
  push_u16(1u);  // total entries
  push_u32(cd_size);
  push_u32(cd_offset);
  push_u16(0u);  // comment length

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(ofs.is_open()) << "Failed to create stub archive: " << path;
  ofs.write(out.data(), static_cast<std::streamsize>(out.size()));
  ASSERT_TRUE(ofs.good()) << "Failed to write stub archive: " << path;
}

class ScopedTempFile {
 public:
  explicit ScopedTempFile(const std::string& suffix) {
    static std::atomic<uint64_t> counter{0};
    std::string dir = ::testing::TempDir();
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
      dir.push_back('/');
    }
    std::string pid_str;
#if defined(__linux__)
    pid_str = std::to_string(static_cast<long>(getpid())) + "_";
#endif
    path_ = dir + "deepmd_probe_" + pid_str +
            std::to_string(counter.fetch_add(1)) + suffix;
  }

  ~ScopedTempFile() { std::remove(path_.c_str()); }

  const std::string& path() const { return path_; }

 private:
  std::string path_;
};
#endif  // BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN

#if defined(__linux__) && DEEPMD_TORCH_HAS_GPU
// Query whether CUDA device @p device_index currently has an active primary
// context via libcuda.so.1 without creating a context or requiring CUDA
// headers at compile time. Returns false only when libcuda.so.1 is absent
// (e.g. ROCm/HIP builds).
bool query_cuda_primary_ctx_active(int device_index, int& active) {
  void* cuda_lib = dlopen("libcuda.so.1", RTLD_LAZY);
  if (cuda_lib == nullptr) {
    return false;
  }
  using CuInitFn = int (*)(unsigned int);
  using CuDeviceGetFn = int (*)(int*, int);
  using CuDevicePrimaryCtxGetStateFn = int (*)(int, unsigned int*, int*);
  auto cu_init = reinterpret_cast<CuInitFn>(dlsym(cuda_lib, "cuInit"));
  auto cu_device_get =
      reinterpret_cast<CuDeviceGetFn>(dlsym(cuda_lib, "cuDeviceGet"));
  auto cu_primary_ctx_get_state =
      reinterpret_cast<CuDevicePrimaryCtxGetStateFn>(
          dlsym(cuda_lib, "cuDevicePrimaryCtxGetState"));
  bool ok = false;
  if (cu_init == nullptr || cu_device_get == nullptr ||
      cu_primary_ctx_get_state == nullptr) {
    ADD_FAILURE() << "libcuda.so.1 is loaded but missing primary-context APIs";
  } else {
    int dev = -1;
    unsigned int flags = 0;
    const int init_rc = cu_init(0);
    const int get_rc = (init_rc == 0) ? cu_device_get(&dev, device_index) : -1;
    const int state_rc =
        (get_rc == 0) ? cu_primary_ctx_get_state(dev, &flags, &active) : -1;
    if (init_rc != 0 || get_rc != 0 || state_rc != 0) {
      ADD_FAILURE() << "CUDA driver primary-context query failed for device "
                    << device_index << " (cuInit=" << init_rc
                    << ", cuDeviceGet=" << get_rc
                    << ", cuDevicePrimaryCtxGetState=" << state_rc << ")";
    } else {
      ok = true;
    }
  }
  dlclose(cuda_lib);
  return ok;
}

// Spawn a fresh runUnitTests_cc process so CUDA driver state is completely
// clean before executing the target probe. Uses posix_spawn with a prepared
// envp so it is safe even if the parent process already initialized CUDA.
void run_fresh_probe_subprocess(const std::string& probe_name,
                                int gpu_rank,
                                int expected_gpu_id) {
  std::vector<std::string> env_storage;
  for (char** env = environ; env != nullptr && *env != nullptr; ++env) {
    const std::string entry(*env);
    if (entry.rfind("DEEPMD_TEST_TORCH_DEVICE_", 0) == 0) {
      continue;
    }
    env_storage.push_back(entry);
  }
  env_storage.push_back("DEEPMD_TEST_TORCH_DEVICE_PROBE=" + probe_name);
  env_storage.push_back("DEEPMD_TEST_TORCH_DEVICE_RANK=" +
                        std::to_string(gpu_rank));
  env_storage.push_back("DEEPMD_TEST_TORCH_DEVICE_EXPECTED_GPU=" +
                        std::to_string(expected_gpu_id));

  std::vector<char*> envp;
  envp.reserve(env_storage.size() + 1);
  for (auto& entry : env_storage) {
    envp.push_back(&entry[0]);
  }
  envp.push_back(nullptr);

  std::string exe = "/proc/self/exe";
  std::string arg_disabled = "--gtest_also_run_disabled_tests";
  std::string arg_filter =
      "--gtest_filter=TestTorchDeviceSelection.DISABLED_FreshProcessProbe";
  char* argv[] = {&exe[0], &arg_disabled[0], &arg_filter[0], nullptr};

  std::fflush(stdout);
  std::fflush(stderr);
  pid_t pid = -1;
  const int spawn_rc =
      posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv, envp.data());
  ASSERT_EQ(spawn_rc, 0) << "posix_spawn failed for probe " << probe_name
                         << " (errno=" << spawn_rc << ")";

  int status = 0;
  pid_t waited = -1;
  do {
    waited = waitpid(pid, &status, 0);
  } while (waited == -1 && errno == EINTR);
  ASSERT_EQ(waited, pid) << "waitpid failed for probe " << probe_name;
  ASSERT_TRUE(WIFEXITED(status))
      << "Fresh-process probe '" << probe_name << "' terminated abnormally";
  EXPECT_EQ(WEXITSTATUS(status), 0)
      << "Fresh-process probe '" << probe_name << "' failed";
}
#endif  // defined(__linux__) && DEEPMD_TORCH_HAS_GPU

}  // namespace

TEST(TestTorchDeviceSelection, CpuLibTorchUsesTorchFallback) {
  if (torch_has_gpu_support()) {
    GTEST_SKIP() << "This regression requires a CPU-only LibTorch build.";
  }
  int gpu_id = -1;
  bool gpu_enabled = true;
  ASSERT_NO_THROW(preselect_torch_device(/*gpu_rank=*/7, gpu_id, gpu_enabled));
  EXPECT_EQ(gpu_id, 0);
  EXPECT_FALSE(gpu_enabled);
}

#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
TEST(TestNativeSpinPTExptInit, rejects_in_memory_file_content) {
  ScopedTempFile stub(".pt2");
  const std::string metadata = R"({"spin_scheme":"native"})";
  ASSERT_NO_FATAL_FAILURE(
      write_single_entry_zip(stub.path(), "extra/metadata.json", metadata));
  ASSERT_EQ(ptexpt::read_zip_entry(stub.path(), "extra/metadata.json"),
            metadata);

  deepmd::DeepSpin ds;
  try {
    ds.init(stub.path(), 0, "unsupported in-memory model");
    FAIL() << "Expected in-memory .pt2 loading to be rejected.";
  } catch (const deepmd::deepmd_exception& error) {
    EXPECT_NE(std::string(error.what())
                  .find("In-memory file_content loading is not supported"),
              std::string::npos);
  }
}
#endif

#if DEEPMD_TORCH_HAS_GPU
#if defined(__linux__)
// Child-process entry point spawned by the parent multi-GPU / driver tests
// below. Must not make any CUDA/Torch calls before running the requested probe
// so GPU 0 primary-context state reflects only the code under test.
TEST(TestTorchDeviceSelection, DISABLED_FreshProcessProbe) {
  const char* probe_env = std::getenv("DEEPMD_TEST_TORCH_DEVICE_PROBE");
  const char* rank_env = std::getenv("DEEPMD_TEST_TORCH_DEVICE_RANK");
  const char* expected_env =
      std::getenv("DEEPMD_TEST_TORCH_DEVICE_EXPECTED_GPU");
  ASSERT_NE(probe_env, nullptr);
  ASSERT_NE(rank_env, nullptr);
  ASSERT_NE(expected_env, nullptr);

  const std::string probe(probe_env);
  const int gpu_rank = std::atoi(rank_env);
  const int expected_gpu = std::atoi(expected_env);

  if (probe == "driver_ctx_detector_sanity") {
    int active_before = -1;
    if (!query_cuda_primary_ctx_active(0, active_before)) {
      GTEST_SKIP() << "CUDA driver library libcuda.so.1 is not available.";
    }
    EXPECT_EQ(active_before, 0)
        << "Fresh process should not have an active primary context on GPU 0";
    EXPECT_EQ(torch::ones({1}, torch::TensorOptions().device(torch::kCUDA))
                  .device()
                  .index(),
              0);
    int active_after = -1;
    ASSERT_TRUE(query_cuda_primary_ctx_active(0, active_after));
    EXPECT_EQ(active_after, 1)
        << "Primary-context detector failed to observe GPU 0 allocation";
    return;
  }

  if (probe == "helper") {
    int gpu_id = -1;
    bool gpu_enabled = false;
    preselect_torch_device(gpu_rank, gpu_id, gpu_enabled);
    EXPECT_TRUE(gpu_enabled);
    EXPECT_EQ(gpu_id, expected_gpu);
  } else if (probe == "DeepPotPT") {
    deepmd::DeepPot dp;
    EXPECT_THROW(dp.init("nonexistent_probe_model.pth", gpu_rank),
                 deepmd::deepmd_exception);
  } else if (probe == "DeepSpinPT") {
    deepmd::DeepSpin ds;
    EXPECT_THROW(ds.init("nonexistent_probe_model.pth", gpu_rank),
                 deepmd::deepmd_exception);
  } else if (probe == "DeepTensorPT") {
    deepmd::DeepTensor dt;
    EXPECT_THROW(dt.init("nonexistent_probe_model.pth", gpu_rank),
                 deepmd::deepmd_exception);
#if BUILD_PT_EXPT
  } else if (probe == "DeepPotPTExpt") {
    deepmd::DeepPot dp;
    EXPECT_THROW(dp.init("nonexistent_probe_model.pt2", gpu_rank),
                 deepmd::deepmd_exception);
#endif
#if BUILD_PT_EXPT_SPIN
  } else if (probe == "DeepSpinPTExpt") {
    deepmd::DeepSpin ds;
    EXPECT_THROW(ds.init("nonexistent_probe_model.pt2", gpu_rank),
                 deepmd::deepmd_exception);
#endif
#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
  } else if (probe == "NativeSpinPTExpt") {
    ScopedTempFile stub(".pt2");
    const std::string metadata = R"({"spin_scheme":"native"})";
    ASSERT_NO_FATAL_FAILURE(
        write_single_entry_zip(stub.path(), "extra/metadata.json", metadata));
    deepmd::DeepSpin ds;
    EXPECT_THROW(ds.init(stub.path(), gpu_rank), deepmd::deepmd_exception);
#endif
  } else {
    FAIL() << "Unknown device-selection probe: " << probe;
  }

  ASSERT_NE(expected_gpu, 0)
      << "GPU 0 non-creation probe requires a non-zero target GPU";
  EXPECT_EQ(
      c10::impl::VirtualGuardImpl(c10::DeviceType::CUDA).getDevice().index(),
      expected_gpu)
      << "Probe '" << probe << "' did not select expected GPU " << expected_gpu;
  EXPECT_EQ(torch::ones({1}, torch::TensorOptions().device(torch::kCUDA))
                .device()
                .index(),
            expected_gpu)
      << "Probe '" << probe << "' did not allocate on expected GPU "
      << expected_gpu;

  int active0 = -1;
  int active_target = -1;
  if (query_cuda_primary_ctx_active(0, active0) &&
      query_cuda_primary_ctx_active(expected_gpu, active_target)) {
    EXPECT_EQ(active0, 0) << "Probe '" << probe
                          << "' created an unwanted primary context on GPU 0";
    EXPECT_EQ(active_target, 1)
        << "Probe '" << probe
        << "' expected an active primary context on target GPU "
        << expected_gpu;
  }
}

TEST(TestTorchDeviceSelection, CudaPrimaryCtxDetectorObservesContextCreation) {
  if (torch::cuda::device_count() < 1) {
    GTEST_SKIP() << "This regression requires at least one visible GPU.";
  }
  run_fresh_probe_subprocess("driver_ctx_detector_sanity", /*gpu_rank=*/0,
                             /*expected_gpu_id=*/0);
}
#endif  // defined(__linux__)

TEST(TestTorchDeviceSelection, SelectsRankLocalRuntimeDevice) {
  const int count = torch::cuda::device_count();
  if (count < 2) {
    GTEST_SKIP() << "This regression requires two visible GPUs.";
  }
  // Exercise the actual current device, including toolkit-disabled builds
  // where computing gpu_id alone would leave allocations on GPU 0.
  c10::DeviceGuard restore(c10::Device(c10::DeviceType::CUDA, 0));
  int gpu_id = -1;
  bool gpu_enabled = false;
  preselect_torch_device(count + 1, gpu_id, gpu_enabled);
  EXPECT_TRUE(gpu_enabled);
  EXPECT_EQ(gpu_id, 1);
  EXPECT_EQ(
      c10::impl::VirtualGuardImpl(c10::DeviceType::CUDA).getDevice().index(),
      1);
  EXPECT_EQ(torch::ones({1}, torch::TensorOptions().device(torch::kCUDA))
                .device()
                .index(),
            1);
#if defined(__linux__)
  // Also verify in a clean process that preselection leaves GPU 0 without a
  // CUDA primary context (issue #4171).
  run_fresh_probe_subprocess("helper", count + 1, /*expected_gpu_id=*/1);
#endif
}

#if defined(__linux__)
TEST(TestTorchDeviceSelection,
     InitPathsPreselectRankLocalDeviceWithoutGpu0Context) {
  const int count = torch::cuda::device_count();
  if (count < 2) {
    GTEST_SKIP() << "This regression requires two visible GPUs.";
  }
  std::vector<std::string> probes = {"DeepPotPT", "DeepSpinPT", "DeepTensorPT"};
#if BUILD_PT_EXPT
  probes.push_back("DeepPotPTExpt");
#endif
#if BUILD_PT_EXPT_SPIN
  probes.push_back("DeepSpinPTExpt");
#endif
#if BUILD_PT_EXPT_SPIN && BUILD_PT_EXPT_NATIVE_SPIN
  probes.push_back("NativeSpinPTExpt");
#endif
  for (const auto& probe : probes) {
    SCOPED_TRACE(probe);
    run_fresh_probe_subprocess(probe, count + 1, /*expected_gpu_id=*/1);
  }
}
#endif  // defined(__linux__)
#endif  // DEEPMD_TORCH_HAS_GPU

TEST(TestNeighborListData, CompactCanonicalGraphDropsMaskedGuards) {
  GraphTensorPack graph;
  graph.atype = torch::tensor({0}, torch::kInt64);
  graph.n_node = torch::tensor({1}, torch::kInt64);
  graph.n_local = torch::tensor({1}, torch::kInt64);
  graph.edge_index = torch::tensor({{0, 0, 0}, {0, 0, 0}}, torch::kInt64);
  graph.edge_vec = torch::tensor(
      {{1.5, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}, torch::kFloat64);
  graph.edge_mask = torch::tensor({true, false, false}, torch::kBool);
  graph.destination_order = torch::tensor({0, 1, 2}, torch::kInt64);
  graph.destination_row_ptr = torch::tensor({0, 1}, torch::kInt64);
  graph.source_order = torch::tensor({0, 1, 2}, torch::kInt64);
  graph.source_row_ptr = torch::tensor({0, 1}, torch::kInt64);

  const auto compact = compactCanonicalGraph(graph);
  EXPECT_EQ(compact.source.scalar_type(), torch::kInt32);
  EXPECT_EQ(compact.source.numel(), 2);
  EXPECT_EQ(compact.edge_vec.scalar_type(), torch::kFloat32);
  EXPECT_EQ(compact.edge_vec.size(0), 2);
  EXPECT_TRUE(
      torch::equal(compact.source_order, torch::tensor({0, 1}, torch::kInt64)));
  EXPECT_EQ(compact.destination_row_ptr.select(0, 1).item<std::int64_t>(), 1);
  EXPECT_EQ(compact.source_row_ptr.select(0, 1).item<std::int64_t>(), 1);
}

TEST(TestEdgeTensorPack, CreateEdgeTensorsUsesRowCenters) {
  const torch::Device device(torch::kCPU);
  const std::vector<std::vector<int>> nlist = {{0}, {1}};
  const std::vector<int> centers = {2, 0};
  const std::vector<double> coord = {
      0.0, 0.0, 0.0,  // atom 0
      1.0, 0.0, 0.0,  // atom 1
      2.0, 0.0, 0.0,  // atom 2
  };
  const std::vector<std::int64_t> mapping = {0, 1, 2};

  const auto pack = createEdgeTensors(nlist, coord, mapping, 3, 3, device,
                                      /*with_geometry=*/true, &centers);

  ASSERT_EQ(pack.edge_index.size(1), 4);
  EXPECT_EQ(pack.edge_index.select(0, 0).select(0, 0).item<int64_t>(), 0);
  EXPECT_EQ(pack.edge_index.select(0, 1).select(0, 0).item<int64_t>(), 2);
  EXPECT_EQ(pack.edge_index_ext.select(0, 1).select(0, 0).item<int64_t>(), 2);
  EXPECT_DOUBLE_EQ(pack.edge_vec.select(0, 0).select(0, 0).item<double>(),
                   -2.0);
  EXPECT_EQ(pack.edge_index.select(0, 0).select(0, 1).item<int64_t>(), 1);
  EXPECT_EQ(pack.edge_index.select(0, 1).select(0, 1).item<int64_t>(), 0);
  EXPECT_DOUBLE_EQ(pack.edge_vec.select(0, 1).select(0, 0).item<double>(), 1.0);

  GraphTensorPack graph;
  graph.edge_index = pack.edge_index;
  graph.edge_vec = pack.edge_vec;
  graph.edge_mask = pack.edge_mask;
  buildGraphCSR(graph, 3);
  EXPECT_TRUE(torch::equal(graph.destination_order,
                           torch::tensor({1, 0, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.destination_row_ptr,
                           torch::tensor({0, 1, 1, 2}, torch::kInt64)));

  canonicalizeGraphPayload(graph, 3);
  EXPECT_TRUE(torch::equal(graph.destination_order,
                           torch::tensor({0, 1, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.edge_index.select(0, 1),
                           torch::tensor({0, 2, 0, 0}, torch::kInt64)));
}

TEST(TestEdgeTensorPack, CompactFiltersSkinTopologyAndAppendsDummies) {
  const torch::Device device(torch::kCPU);
  const std::vector<std::vector<int>> nlist = {{1, 2}, {0}};
  const std::vector<double> coord = {
      0.0, 0.0, 0.0,  // atom 0
      0.5, 0.0, 0.0,  // atom 1, inside cutoff
      2.0, 0.0, 0.0,  // atom 2, skin-only ghost
  };
  const std::vector<std::int64_t> mapping = {0, 1, 0};

  const auto skin_topology =
      createEdgeTensors(nlist, coord, mapping, 2, 3, device,
                        /*with_geometry=*/false);
  ASSERT_EQ(skin_topology.edge_index.size(1), 3);
  ASSERT_EQ(skin_topology.edge_index_ext.size(1), 3);
  EXPECT_FALSE(skin_topology.edge_vec.defined());
  EXPECT_FALSE(skin_topology.edge_mask.defined());

  const auto coord_tensor =
      torch::tensor(coord, torch::TensorOptions().dtype(torch::kFloat64))
          .view({1, 3, 3});
  const auto compact =
      compactEdgeTensors(skin_topology.edge_index, skin_topology.edge_index_ext,
                         coord_tensor, /*rcut=*/1.0);

  ASSERT_EQ(compact.edge_index.size(1), 4);
  ASSERT_EQ(compact.edge_index_ext.size(1), 4);
  ASSERT_EQ(compact.edge_vec.size(0), 4);
  ASSERT_EQ(compact.edge_mask.size(0), 4);
  EXPECT_EQ(compact.edge_mask.sum().item<int64_t>(), 2);
  EXPECT_FALSE(compact.edge_mask.select(0, 2).item<bool>());
  EXPECT_FALSE(compact.edge_mask.select(0, 3).item<bool>());

  GraphTensorPack graph;
  graph.edge_index = compact.edge_index;
  graph.edge_mask = compact.edge_mask;
  buildGraphCSR(graph, 2, /*destination_sorted=*/true);
  EXPECT_TRUE(torch::equal(graph.destination_order,
                           torch::tensor({0, 1, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.destination_row_ptr,
                           torch::tensor({0, 1, 2}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.source_order,
                           torch::tensor({1, 0, 2, 3}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.source_row_ptr,
                           torch::tensor({0, 1, 2}, torch::kInt64)));
}

TEST(TestEdgeTensorPack, CanonicalizeGraphPayloadIsStableWithinDestination) {
  GraphTensorPack graph;
  graph.edge_index = torch::tensor({{2, 1, 0, 0}, {1, 0, 0, 0}},
                                   torch::TensorOptions().dtype(torch::kInt64));
  graph.edge_vec =
      torch::arange(12, torch::TensorOptions().dtype(torch::kFloat64))
          .reshape({4, 3});
  graph.edge_mask = torch::tensor({true, true, true, false});

  canonicalizeGraphPayload(graph, 3);

  EXPECT_TRUE(torch::equal(graph.edge_index.select(0, 0),
                           torch::tensor({1, 0, 2, 0}, torch::kInt64)));
  EXPECT_TRUE(torch::equal(graph.destination_order,
                           torch::tensor({0, 1, 2, 3}, torch::kInt64)));
}

TEST(TestEdgeTensorPack, CanonicalizeGraphPayloadPreservesCudaDevice) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is unavailable";
  }
  const auto options = torch::TensorOptions().device(torch::kCUDA);
  GraphTensorPack graph;
  graph.edge_index =
      torch::tensor({{2, 1, 0, 0}, {1, 0, 0, 0}}, options.dtype(torch::kInt64));
  graph.edge_vec =
      torch::arange(12, options.dtype(torch::kFloat64)).reshape({4, 3});
  graph.edge_mask =
      torch::tensor({true, true, true, false}, options.dtype(torch::kBool));

  canonicalizeGraphPayload(graph, 3);

  EXPECT_TRUE(graph.destination_order.device().is_cuda());
  EXPECT_TRUE(graph.destination_row_ptr.device().is_cuda());
  EXPECT_TRUE(graph.source_order.device().is_cuda());
  EXPECT_TRUE(graph.source_row_ptr.device().is_cuda());
  EXPECT_TRUE(
      torch::equal(graph.edge_index.select(0, 0).cpu(),
                   torch::tensor({1, 0, 2, 0},
                                 torch::TensorOptions().dtype(torch::kInt64))));
}

#endif

}  // namespace deepmd
