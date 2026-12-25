// The TorchScript export of the PFN energy regression on the device gives the energies of onnxruntime on the host,
// on images with distinct values in each layer, slot and channel, run in padded batches of fixed size.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include <onnxruntime/onnxruntime_cxx_api.h>
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/AlpakaModel.h"
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/QueueGuard.h"

// The torch headers define CHECK. Keep catch2 as the last include, so that CHECK is the catch2 macro.
#undef CHECK
#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {

  constexpr auto s_tag = "[" ALPAKA_TYPE_ALIAS_NAME(testPFNEnergyTorch) "]";
  constexpr int64_t kLayers = 50, kSlots = 10, kFeatures = 7, kRow = kLayers * kSlots * kFeatures;
  constexpr int64_t kBatch = 512;

  // Sparse images: about a third of the slots hold a layer cluster.
  std::vector<float> images(int64_t rows, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::exponential_distribution<float> e(0.5f);
    std::vector<float> x(rows * kRow, 0.f);
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t s = 0; s < kSlots; ++s) {
          if (u(rng) > 0.3f)
            continue;
          float* f = x.data() + r * kRow + (l * kSlots + s) * kFeatures;
          f[0] = e(rng) * (1.f + 0.02f * l);
          f[1] = 1.5f + 1.5f * u(rng);
          f[2] = 6.28f * u(rng) - 3.14f;
          f[3] = 300.f * u(rng) - 150.f;
          f[4] = 300.f * u(rng) - 150.f;
          f[5] = 320.f + 4.f * l;
          f[6] = 1.f + std::floor(40.f * u(rng));
        }
    return x;
  }

  std::vector<float> onnxEnergies(std::vector<float> x, int64_t rows) {
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "testPFNEnergyTorch");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(
        env,
        edm::FileInPath("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx").fullPath().c_str(),
        options);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* inputNames[] = {"input", "input_tr_features"};
    const char* outputNames[] = {"enreg_output"};
    std::vector<float> features(64 * kFeatures, 0.f);
    std::vector<float> energies;
    for (int64_t start = 0; start < rows; start += 64) {
      const int64_t n = std::min<int64_t>(64, rows - start);
      const int64_t imageShape[] = {n, kLayers, kSlots, kFeatures};
      const int64_t featureShape[] = {n, kFeatures};
      Ort::Value inputs[] = {Ort::Value::CreateTensor<float>(memory, x.data() + start * kRow, n * kRow, imageShape, 4),
                             Ort::Value::CreateTensor<float>(memory, features.data(), n * kFeatures, featureShape, 2)};
      auto out = session.Run(Ort::RunOptions{nullptr}, inputNames, inputs, 2, outputNames, 1);
      const float* e = out[0].GetTensorData<float>();
      energies.insert(energies.end(), e, e + n);
    }
    return energies;
  }

  // The energies of the rows, in padded batches of kBatch rows on the device of the queue.
  std::vector<float> torchEnergies(Queue& queue,
                                   ALPAKA_ACCELERATOR_NAMESPACE::torch::AlpakaModel& model,
                                   const std::vector<float>& x,
                                   int64_t rows) {
    const int64_t padded = (rows + kBatch - 1) / kBatch * kBatch;
    auto host = cms::alpakatools::make_host_buffer<float[]>(queue, padded * kRow);
    std::fill(host.data(), host.data() + padded * kRow, 0.f);
    std::copy(x.begin(), x.begin() + rows * kRow, host.data());
    auto input = cms::alpakatools::make_device_buffer<float[]>(queue, padded * kRow);
    auto output = cms::alpakatools::make_device_buffer<float[]>(queue, padded);
    alpaka::memcpy(queue, input, host);
    {
      ALPAKA_ACCELERATOR_NAMESPACE::torch::QueueGuard guard(queue);
      const auto device = cms::torch::alpakatools::getDevice(queue);
      const auto options = ::torch::TensorOptions().dtype(::torch::kFloat).device(device);
      ::torch::NoGradGuard noGrad;
      for (int64_t start = 0; start < padded; start += kBatch) {
        auto in = ::torch::from_blob(input.data() + start * kRow, {kBatch, kLayers, kSlots, kFeatures}, options);
        auto out = ::torch::from_blob(output.data() + start, {kBatch, 1}, options);
        std::vector<::torch::IValue> args{in};
        out.copy_(model.forward(args).toTensor());
      }
    }
    auto energies = cms::alpakatools::make_host_buffer<float[]>(queue, padded);
    alpaka::memcpy(queue, energies, output);
    alpaka::wait(queue);
    return std::vector<float>(energies.data(), energies.data() + rows);
  }

}  // namespace

TEST_CASE("PFN energy regression in TorchScript on the device", s_tag) {
  const auto& devices = cms::alpakatools::devices<Platform>();
  REQUIRE(not devices.empty());
  Queue queue(devices[0]);

  ALPAKA_ACCELERATOR_NAMESPACE::torch::AlpakaModel model(
      edm::FileInPath("RecoTICL/Inference/data/pfnEnergy/energy_v1.pt").fullPath());
  {
    ALPAKA_ACCELERATOR_NAMESPACE::torch::QueueGuard guard(queue);
    model.to(queue);
  }

  SECTION("the energies of onnxruntime") {
    constexpr int64_t rows = 3000;
    const auto x = images(rows, 7);
    const auto reference = onnxEnergies(x, rows);
    const auto result = torchEnergies(queue, model, x, rows);
    double maxRelative = 0.;
    for (int64_t r = 0; r < rows; ++r)
      maxRelative = std::max(
          maxRelative, std::abs(double(result[r]) - reference[r]) / std::max(std::abs(double(reference[r])), 1e-6));
    std::cout << std::scientific << "rows " << rows << " max relative difference " << maxRelative << std::endl;
    // PyTorch runs the convolutions in TF32, with a 10-bit mantissa, on the GPUs that have it
    REQUIRE(maxRelative < 5e-4);
  }

  SECTION("the time of one event") {
    constexpr int64_t rows = 800;
    const auto x = images(rows, 11);
    for (int i = 0; i < 5; ++i)
      torchEnergies(queue, model, x, rows);
    constexpr int repeats = 50;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i)
      torchEnergies(queue, model, x, rows);
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "rows " << rows << " ms per event " << elapsed.count() / repeats << std::endl;
  }
}
