// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cuda_runtime_api.h>
#include <deepmd/c_api.h>

#include <array>
#include <cmath>
#include <cstdio>

#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #condition); \
      return 1;                                                              \
    }                                                                        \
  } while (0)

namespace {
struct Data {
  double first[3][9] = {{6}, {3, 3, 0, 3, 3}, {NAN}};
  float second[3][9] = {{2}, {1, 1, 0, 1, 1}, {NAN}};
  int64_t atoms[3] = {2, 2, 0};
  double values[3] = {};
  uint8_t valid[3] = {};
  int32_t failure = 0;
};
}  // namespace

int main() {
  int devices = 0;
  const auto status = cudaGetDeviceCount(&devices);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && !devices)) {
    return 77;
  }
  CHECK(status == cudaSuccess);
  Data host;
  Data* data = nullptr;
  CHECK(cudaMalloc(reinterpret_cast<void**>(&data), sizeof(Data)) ==
        cudaSuccess);
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
        cudaSuccess);
  CHECK(cudaMemcpyAsync(data, &host, sizeof(Data), cudaMemcpyHostToDevice,
                        stream) == cudaSuccess);
  const DP_Device device{DP_CUDA, 0};
  const DP_Stream execution{device, stream};
  const int64_t shape[] = {3, 3, 3};
  const int64_t one = 1;
  const DP_Buffer flag{
      &data->failure,
      {device, DP_INT32, 1, &one, nullptr, sizeof host.failure}};
  const DP_View counts{
      data->atoms, {device, DP_INT64, 1, shape, nullptr, sizeof host.atoms}};
  const DP_View a{data->first,
                  {device, DP_FLOAT64, 3, shape, nullptr, sizeof host.first}};
  const DP_View b{data->second,
                  {device, DP_FLOAT32, 3, shape, nullptr, sizeof host.second}};
  const DP_Destination output{
      {data->values,
       {device, DP_FLOAT64, 1, shape, nullptr, sizeof host.values}},
      {data->valid, {device, DP_BOOL, 1, shape, nullptr, sizeof host.valid}},
      &flag};

  // The two halves have distinct predictions. Averaging independent group
  // deviations would give zero instead of the full ensemble spread.
  std::array<DP_View, 64> members;
  for (std::size_t i = 0; i < members.size(); ++i) {
    members[i] = i < members.size() / 2 ? a : b;
  }
  double level = 0.5;
  DP_Comparison input{"virial", members.data(), members.size(), nullptr,
                      &counts,  &level,         &execution};
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, nullptr) == DP_OK);
  CHECK(cudaMemcpyAsync(&host, data, sizeof(Data), cudaMemcpyDeviceToHost,
                        stream) == cudaSuccess);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
  CHECK(!host.failure && host.valid[0] && host.valid[1] && !host.valid[2]);
  CHECK(std::abs(host.values[0] - 0.4) < 1e-14);
  CHECK(std::abs(host.values[1] - 0.4) < 1e-14);

  // Capture a failed comparison and a successful one on the same stream.
  // Group acceptance checks the shared flag once, after both kernels.
  input.member_count = 2;
  members[1] = b;
  cudaGraph_t graph;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess);
  CHECK(cudaMemsetAsync(data->first, 0xff, sizeof(double), stream) ==
        cudaSuccess);
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, nullptr) == DP_OK);
  CHECK(cudaMemsetAsync(data->first, 0, sizeof(double), stream) == cudaSuccess);
  CHECK(dp_deviation(DP_ABI_VERSION, &input, &output, nullptr) == DP_OK);
  CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
  level = 1.;
  members.fill({});
  cudaGraphExec_t replay;
  CHECK(cudaGraphInstantiateWithFlags(&replay, graph, 0) == cudaSuccess);
  CHECK(cudaGraphLaunch(replay, stream) == cudaSuccess);
  CHECK(cudaMemcpyAsync(&host, data, sizeof(Data), cudaMemcpyDeviceToHost,
                        stream) == cudaSuccess);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
  CHECK(host.failure == 1 && host.valid[0] && host.valid[1] && !host.valid[2]);
  CHECK(std::abs(host.values[1] - 0.4) < 1e-14);
  CHECK(cudaGraphExecDestroy(replay) == cudaSuccess);
  CHECK(cudaGraphDestroy(graph) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  CHECK(cudaFree(data) == cudaSuccess);
  return 0;
}
