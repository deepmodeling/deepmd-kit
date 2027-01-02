// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deepmd/deepmd.hpp>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

struct Stream {
  cudaStream_t handle;
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(handle); }
};

template <typename T, size_t Size>
struct Buffer {
  T* data;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer() {
    check(cudaMalloc(reinterpret_cast<void**>(&data), Size * sizeof(T)));
  }
  ~Buffer() { cudaFree(data); }

  void upload(const std::array<T, Size>& values) {
    check(cudaMemcpy(data, values.data(), Size * sizeof(T),
                     cudaMemcpyHostToDevice));
  }
};

struct Gate {
  std::atomic<bool> open{false};
  std::atomic<bool> timeout{false};

  cudaStream_t stream;
  explicit Gate(cudaStream_t stream) : stream(stream) {
    check(cudaLaunchHostFunc(stream, wait, this));
  }
  ~Gate() {
    open = true;
    cudaStreamSynchronize(stream);
  }
  static void CUDART_CB wait(void* context) {
    auto& gate = *static_cast<Gate*>(context);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!gate.open) {
      if (std::chrono::steady_clock::now() >= deadline) {
        gate.timeout = true;
        return;
      }
      std::this_thread::yield();
    }
  }
};

void CUDART_CB delay(void*) {
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

constexpr DP_Device device{DP_CUDA, 0};
constexpr double padding = 12345.;

void write_strided_force(deepmd::Session& session,
                         DP_Call call,
                         cudaStream_t reader,
                         Buffer<double, 18>& storage) {
  // The last component is at index 16. Reject one byte short of its end
  // without touching any component, then retry with exactly enough space.
  const int64_t strides[]{18, 6, 2};
  DP_Buffer force{storage.data, call.frames.positions->layout};
  force.layout.strides = strides;
  force.layout.accessible_bytes = 17 * sizeof(double) - 1;
  DP_OutputRequest request{"force", &force, nullptr};
  call.outputs = &request;
  call.output_count = 1;
  std::array<double, 18> sentinel;
  sentinel.fill(padding);
  storage.upload(sentinel);
  try {
    session.submit(call);
    throw std::runtime_error("Accepted a short strided force buffer.");
  } catch (const deepmd::Error& error) {
    require(error.status == DP_INSUFFICIENT_CAPACITY, "Unexpected span error.");
  }
  std::array<double, 18> values;
  check(cudaMemcpy(values.data(), storage.data, sizeof(values),
                   cudaMemcpyDeviceToHost));
  require(values == sentinel, "A rejected submission wrote to the buffer.");

  // Work on the producer must leave another thread's recording intact.
  ++force.layout.accessible_bytes;
  check(cudaStreamBeginCapture(reader, cudaStreamCaptureModeThreadLocal));
  auto pending =
      std::async(std::launch::async, [&] { session.evaluate(call).release(); });
  pending.wait();
  cudaGraph_t recording;
  check(cudaStreamEndCapture(reader, &recording));
  check(cudaGraphDestroy(recording));
  pending.get();
}

void pinned_cells(deepmd::Session& session, DP_Call call, cudaStream_t stream) {
  // Delay production so a premature host read observes the wrong lattice.
  double* data;
  check(cudaMallocHost(reinterpret_cast<void**>(&data), 9 * sizeof(double)));
  std::unique_ptr<double, decltype(&cudaFreeHost)> storage(data, cudaFreeHost);
  DP_View lattice{data, call.frames.cell->layout};
  lattice.layout.device = {DP_CPU, 0};
  call.frames.cell = &lattice;
  Buffer<double, 9> staged;
  staged.upload({2.6, 3.2, 4.3, 2.6, 3.2, 4.3, 2.3, 4.5, 1.4});
  auto produce = [&] {
    check(cudaLaunchHostFunc(stream, delay, nullptr));
    check(cudaMemcpyAsync(data, staged.data, 9 * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
  };
  std::fill_n(data, 9, 0.);
  data[0] = data[4] = data[8] = 10.;
  produce();
  try {
    session.submit(call);
    throw std::runtime_error("A singular pinned cell was accepted.");
  } catch (const deepmd::Error& error) {
    require(error.status == DP_INVALID_ARGUMENT, "Unexpected lattice error.");
  }
  staged.upload({-10., 0., 0., 0., 10., 0., 0., 0., 10.});
  produce();
  session.evaluate(call);
}

void run(const char* path) {
  int count;
  check(cudaGetDeviceCount(&count));
  check(cudaSetDevice(0));
  Stream producer, reader, alternate;
  const DP_Stream submit{device, producer.handle};
  const DP_Stream consume{device, reader.handle};
  const DP_Stream other_producer{device, alternate.handle};

  Buffer<double, 9> positions, cell, forces, initial, updated;
  Buffer<int64_t, 3> types;
  Buffer<uint8_t, 3> mask;
  Buffer<double, 19> retained;
  Buffer<double, 1> delayed, energy;
  std::array<double, 9> xyz{5.9572, 5., 5., 5., 5., 5., 4.76, 5.927, 5.};
  initial.upload(xyz);
  xyz[0] += 0.05;
  positions.upload(xyz);
  updated.upload(xyz);
  cell.upload({10., 0., 0., 0., 10., 0., 0., 0., 10.});
  types.upload({1, 0, 1});
  const int64_t matrix[]{1, 3, 3};
  const uint8_t periodic[]{1, 1, 1};
  const DP_View coordinates{
      positions.data, {device, DP_FLOAT64, 3, matrix, nullptr, sizeof(xyz)}};
  const DP_View box{cell.data,
                    {device, DP_FLOAT64, 3, matrix, nullptr, sizeof(xyz)}};
  const DP_View elements{
      types.data, {device, DP_INT64, 2, matrix, nullptr, 3 * sizeof(int64_t)}};
  const DP_View pbc{
      periodic, {{DP_CPU, 0}, DP_BOOL, 2, matrix, nullptr, sizeof(periodic)}};
  const DP_Buffer force_buffer{forces.data, coordinates.layout};
  const DP_Buffer valid_buffer{mask.data,
                               {device, DP_BOOL, 2, matrix, nullptr, 3}};
  DP_OutputRequest outputs[] = {{"energy", nullptr, nullptr},
                                {"force", nullptr, nullptr},
                                {"virial", nullptr, nullptr}};
  DP_Call call{};
  call.frames.positions = &coordinates;
  call.frames.cell = &box;
  call.frames.atom_types = elements;
  call.frames.pbc = pbc;
  call.outputs = outputs;
  call.output_count = 3;
  call.stream = &submit;

  deepmd::Program program(path);
  const auto& info = program.describe();
  require(info.type_count == 2 && std::string_view(info.type_map[0]) == "O" &&
              std::string_view(info.type_map[1]) == "H",
          "Expected the oxygen-hydrogen type map.");
  const DP_EntryInfo* entry = nullptr;
  for (size_t i = 0; i < info.entry_count; ++i) {
    const auto& item = info.entries[i];
    if (item.device_kind == DP_CUDA && item.boundary == DP_PERIODIC) {
      entry = &item;
      break;
    }
  }
  require(entry, "Missing periodic CUDA entry.");
  Buffer<int64_t, 4> offsets;
  Buffer<int64_t, 6> source;
  Buffer<int64_t, 18> shifts;
  const int64_t row_shape[] = {4};
  const int64_t edge_shape[] = {6, 3};
  DP_Neighbors candidates{};
  candidates.offsets = {
      offsets.data,
      {device, DP_INT64, 1, row_shape, nullptr, 4 * sizeof(int64_t)}};
  candidates.source = {
      source.data,
      {device, DP_INT64, 1, edge_shape, nullptr, 6 * sizeof(int64_t)}};
  candidates.image_shifts = {
      shifts.data,
      {device, DP_INT64, 2, edge_shape, nullptr, 18 * sizeof(int64_t)}};
  if (entry->layout == DP_CANDIDATES) {
    require(info.cutoff <= 6.0,
            "This neighbor list covers at most 6 angstroms.");
    offsets.upload({0, 2, 4, 6});
    source.upload({1, 2, 0, 2, 0, 1});
    shifts.upload({});
    call.neighbors = &candidates;
  }
  const int previous = count > 1 ? 1 : 0;
  check(cudaSetDevice(previous));
  deepmd::Session session(program, entry->entry_id, device);
  if (previous != 0) {
    Stream other;
    const DP_Stream wrong_device{device, other.handle};
    call.stream = &wrong_device;
    try {
      session.submit(call);
      throw std::runtime_error("A stream from another device was accepted.");
    } catch (const deepmd::Error& error) {
      require(error.status == DP_INVALID_ARGUMENT, "Unexpected stream error.");
    }
    call.stream = &submit;
  }
  // Exercise both a stream change and repeated submissions on one stream.
  for (const auto* stream :
       {&other_producer, &other_producer, &submit, &submit, &submit}) {
    call.stream = stream;
    auto warmup = session.evaluate(call);
    warmup.release();
  }

  int current;
  check(cudaGetDevice(&current));
  require(current == previous,
          "The session changed the caller's current device.");
  check(cudaSetDevice(0));

  pinned_cells(session, call, producer.handle);
  Buffer<double, 18> strided;
  write_strided_force(session, call, reader.handle, strided);

  // Fixed-size programs can enqueue without reading counts. A dynamic
  // neighbor search may need image and edge counts on the host. Delay the
  // input copy in both cases so reading before the producer gives the
  // warm-up geometry instead of the requested one.
  std::optional<Gate> production;
  if (entry->frame_count > 0 && entry->slot_count > 0 &&
      (entry->layout == DP_PADDED || entry->edge_count > 0)) {
    production.emplace(producer.handle);
  } else {
    check(cudaLaunchHostFunc(producer.handle, delay, nullptr));
  }
  check(cudaMemcpyAsync(positions.data, initial.data, sizeof(xyz),
                        cudaMemcpyDeviceToDevice, producer.handle));
  auto first = session.submit(call);
  // The alternate producer needs the initial coordinates, independently
  // of the reader that copies the first result.
  first.wait(&other_producer);

  if (production) {
    first.wait(&consume);
    // A second producer must enqueue behind the first without waiting on
    // the host. Both calls borrow the same unmodified input.
    call.stream = &consume;
    session.submit(call).release(&consume);
    call.stream = &submit;
    production->open = true;
    require(!production->timeout, "The stream dependency blocked the host.");
  }

  // Even if the producer has already completed, waiting on a consumer
  // stream must not synchronize that stream with the host.
  Gate gate(reader.handle);
  if (!production) {
    first.wait(&consume);
    require(!gate.timeout, "Waiting for the consumer stream blocked the host.");
  }
  size_t offset = 0;
  for (const auto& item : outputs) {
    const auto view = first.get_output(item.name);
    const auto& layout = view.values.layout;
    require(layout.device.kind == DP_CUDA && layout.device.index == 0 &&
                layout.dtype == DP_FLOAT64 && !layout.strides,
            "Expected a contiguous double-precision CUDA output.");
    const size_t n = offset == 0 ? 1 : 9;
    require((n == 1 && layout.rank == 1 && layout.shape[0] == 1) ||
                (n == 9 && layout.rank == 3 && layout.shape[0] == 1 &&
                 layout.shape[1] == 3 && layout.shape[2] == 3),
            "Unexpected water result shape.");
    check(cudaMemcpyAsync(retained.data + offset, view.values.data,
                          n * sizeof(double), cudaMemcpyDeviceToDevice,
                          reader.handle));
    offset += n;
  }
  first.release(&consume);

  // Switch producers while the first read is gated.
  // A failed release leaves the result in scope. During stack unwinding
  // its destructor must retain the storage through the queued read, even
  // after a host wait for production.
  const DP_Stream wrong{{DP_CUDA, 1}, reader.handle};
  call.stream = &other_producer;
  try {
    auto pending = session.submit(call);
    pending.wait(&consume);
    check(cudaMemcpyAsync(delayed.data, pending.get_output("force").values.data,
                          sizeof(double), cudaMemcpyDeviceToDevice,
                          reader.handle));
    pending.wait();
    pending.release(&wrong);
    throw std::runtime_error("Release on another device was accepted.");
  } catch (const deepmd::Error& error) {
    require(error.status == DP_INVALID_ARGUMENT, "Unexpected release error.");
  }
  call.stream = &submit;
  check(cudaMemcpyAsync(positions.data, updated.data, sizeof(xyz),
                        cudaMemcpyDeviceToDevice, producer.handle));
  outputs[1].values_buffer = &force_buffer;
  outputs[1].valid_buffer = &valid_buffer;
  auto second = session.submit(call);
  second.wait(nullptr);
  gate.open = true;
  require(!gate.timeout, "Submission waited for an unrelated result reader.");

  // A retained result owns its storage independently of the session.
  double expected_energy;
  check(cudaMemcpy(&expected_energy, second.get_output("energy").values.data,
                   sizeof(double), cudaMemcpyDeviceToHost));
  Gate outstanding(reader.handle);
  second.wait(&consume);
  check(cudaMemcpyAsync(energy.data, second.get_output("energy").values.data,
                        sizeof(double), cudaMemcpyDeviceToDevice,
                        reader.handle));
  session.close();
  outstanding.open = true;
  require(!outstanding.timeout, "Session close waited for a retained result.");
  check(cudaStreamSynchronize(reader.handle));
  const auto force = second.get_output("force");
  require(force.values.data == forces.data && force.valid &&
              force.valid->data == mask.data,
          "Output buffers were not used.");
  std::array<double, 19> data;
  check(cudaMemcpy(data.data(), retained.data, sizeof(data),
                   cudaMemcpyDeviceToHost));
  double previous_force;
  check(cudaMemcpy(&previous_force, delayed.data, sizeof(double),
                   cudaMemcpyDeviceToHost));
  require(std::abs(previous_force - data[1]) < 1e-10,
          "Result destruction invalidated a queued read.");
  std::array<uint8_t, 3> valid;
  check(cudaMemcpy(valid.data(), mask.data, sizeof(valid),
                   cudaMemcpyDeviceToHost));
  require(valid[0] && valid[1] && valid[2], "Unexpected invalid water atom.");
  std::array<double, 9> next;
  std::array<double, 18> previous_layout;
  check(cudaMemcpy(next.data(), forces.data, sizeof(next),
                   cudaMemcpyDeviceToHost));
  check(cudaMemcpy(previous_layout.data(), strided.data,
                   sizeof(previous_layout), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < next.size(); ++i) {
    require(std::isfinite(next[i]) &&
                std::abs(previous_layout[2 * i] - next[i]) < 1e-10 &&
                previous_layout[2 * i + 1] == padding,
            "Rebinding the force buffer changed its values or padding.");
  }
  require(std::abs(data[1] - next[0]) > 1e-7,
          "Changing one coordinate did not change the retained force.");
  second.release(&consume);
  double observed_energy;
  check(cudaMemcpy(&observed_energy, energy.data, sizeof(double),
                   cudaMemcpyDeviceToHost));
  require(observed_energy == expected_energy,
          "Closing a session invalidated a retained energy.");
  for (auto value : data) {
    std::cout << std::setprecision(17) << value << ' ';
  }
  std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Expected a CUDA water .pt2 path.");
    run(argv[1]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
