// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cuda_runtime_api.h>
#include <deepmd/c_api.h>
#include <dlfcn.h>

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <string>

void check_space(void* stream, int device);

namespace {
thread_local cudaStream_t submission_stream;
thread_local int launches;
}  // namespace

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t graph,
                                       cudaStream_t stream) {
  static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(
      dlsym(RTLD_NEXT, "cudaGraphLaunch"));
  assert(launch);
  const auto status = launch(graph, stream);
  if (stream && stream == submission_stream && status == cudaSuccess) {
    ++launches;
  }
  return status;
}

// LAMMPS loads its plugins locally. Resolve the SDK from the loaded library
// so the probe never opens a second copy or substitutes a result.
extern "C" DP_Status dp_submit(DP_Session* session,
                               const DP_Call* call,
                               DP_Result** result,
                               DP_Error* error) {
  auto* sdk = dlopen("libdeepmd.so", RTLD_NOLOAD | RTLD_NOW);
  assert(sdk);
  auto submit = reinterpret_cast<decltype(&dp_submit)>(dlsym(sdk, "dp_submit"));
  assert(submit && submit != dp_submit);

  // Check the execution context and allocation independently of the device
  // indices declared by the Kokkos adapter.
  assert(call->stream && call->stream->handle);
  int device;
  cudaPointerAttributes allocation;
  const auto& positions = *call->frames.positions;
  assert(cudaGetDevice(&device) == cudaSuccess);
  assert(cudaPointerGetAttributes(&allocation, positions.data) == cudaSuccess);
  assert(allocation.device == device &&
         positions.layout.device.index == device);
  assert(call->stream->device.index == device);
  check_space(call->stream->handle, device);

  submission_stream = static_cast<cudaStream_t>(call->stream->handle);
  launches = 0;
  const auto status = submit(session, call, result, error);
  submission_stream = nullptr;
  const auto* domain = call->partition;
  const auto rank = domain ? domain->rank : 0;
  const auto rows = positions.layout.shape[0];
  const auto path = std::string(std::getenv("DEEPMD_TEST_SUBMISSIONS")) + "/" +
                    std::to_string(rank);
  std::ofstream record(path, std::ios::app);
  record << device << ' ' << (domain ? domain->owned_count : rows) << ' '
         << rows << ' ' << call->neighbors->source.layout.shape[0] << ' '
         << (domain ? domain->generation : 0) << ' ' << status << ' '
         << launches << std::endl;
  assert(record);
  dlclose(sdk);
  return status;
}
