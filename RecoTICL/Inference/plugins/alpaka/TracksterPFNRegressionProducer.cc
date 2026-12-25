#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "CondFormats/HGCalObjects/interface/TICLGeomHost.h"
#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/SynchronizingFixedQueueEDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "PhysicsTools/ONNXRuntime/interface/ONNXRuntime.h"
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/AlpakaModel.h"
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/QueueGuard.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/TICLGeomTools.h"
#include "RecoTICL/Inference/interface/TracksterPFNImage.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // The PFN energy regression of the final tracksters of TICLInterpretationProducer without an energy model: a copy of
  // the tracksters where each HGCAL trackster with regressed energy 0 gets its raw energy, up to energyThreshold, or the
  // energy of the model. acquire() fills the images on the host and runs the model: onnxruntime on the host backend, the
  // TorchScript model on a device, in padded batches.
  class TracksterPFNRegressionProducer : public stream::SynchronizingFixedQueueEDProducer<edm::stream::WatchRuns> {
    static constexpr bool kHost = std::is_same_v<Device, alpaka::DevCpu>;
    static constexpr int kOnnxBatch = 64;
    static constexpr uint32_t kDeviceBatch = 512;
    static constexpr int kWarmupIterations = 3;  // on empty inputs, at the beginning of a stream
    // The image that both models read.
    static constexpr int kLayers = 50;
    static constexpr int kClusters = 10;
    static constexpr std::size_t kImageSize = kLayers * kClusters * ticl::TracksterPFNImage::kFeatures;

  public:
    explicit TracksterPFNRegressionProducer(edm::ParameterSet const& config)
        : SynchronizingFixedQueueEDProducer(config),
          trackstersToken_{consumes(config.getParameter<edm::InputTag>("tracksters"))},
          layerClustersToken_{consumes(config.getParameter<edm::InputTag>("layerClusters"))},
          ticlGeomToken_{esConsumes<TICLGeomHost, CaloGeometryRecord, edm::Transition::BeginRun>()},
          outputToken_{produces()},
          energyThreshold_{static_cast<float>(config.getParameter<double>("energyThreshold"))} {
      if constexpr (kHost)
        session_.emplace(config.getParameter<edm::FileInPath>("onnxModel").fullPath());
      else
        model_.emplace(config.getParameter<edm::FileInPath>("regressionModel").fullPath());
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("tracksters", edm::InputTag("ticlTracksterInterpretations"));
      desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"));
      desc.add<edm::FileInPath>("regressionModel", edm::FileInPath("RecoTICL/Inference/data/pfnEnergy/energy_v1.pt"))
          ->setComment("TorchScript model, on a device");
      desc.add<edm::FileInPath>("onnxModel",
                                edm::FileInPath("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx"))
          ->setComment("The same model for onnxruntime, on the host backend");
      desc.add<double>("energyThreshold", 2.5)->setComment("Max raw energy [GeV] that keeps the raw energy");
      descriptions.addWithDefaultLabel(desc);
    }

    void beginStream(edm::StreamID, Queue queue) override {
      if constexpr (not kHost) {
        torch::QueueGuard guard(queue);
        model_->to(queue);
        auto input = cms::alpakatools::make_device_buffer<float[]>(queue, kDeviceBatch * kImageSize);
        auto output = cms::alpakatools::make_device_buffer<float[]>(queue, kDeviceBatch);
        alpaka::memset(queue, input, 0);
        for (int i = 0; i < kWarmupIterations; ++i)
          forward(queue, input.data(), output.data());
        alpaka::wait(queue);
      }
    }

    void beginRun(edm::Run const&, edm::EventSetup const& setup) override {
      tools_.setGeometry(setup.getData(ticlGeomToken_));
    }

    void acquire(device::Event const& event, device::EventSetup const&) override {
      const auto& tracksters = event.get(trackstersToken_);
      const auto& layerClusters = event.get(layerClustersToken_);
      rows_.clear();
      for (unsigned int i = 0; i < tracksters.size(); ++i) {
        const auto& ts = tracksters[i];
        if (ts.regressed_energy() == 0.f and ts.raw_energy() > energyThreshold_ and isHGCal(ts, layerClusters))
          rows_.push_back(i);
      }
      const auto n = static_cast<uint32_t>(rows_.size());
      if (n == 0)
        return;

      ticl::TracksterPFNImage image(layerClusters, tools_, kLayers, kClusters);
      if constexpr (kHost) {
        // onnxruntime in mini-batches, as TracksterInferenceByPFN: "input_tr_features" is not read by the model
        cms::Ort::FloatArrays inputs(2);
        energies_.clear();
        for (uint32_t start = 0; start < n; start += kOnnxBatch) {
          const int64_t m = std::min<uint32_t>(kOnnxBatch, n - start);
          inputs[0].assign(m * kImageSize, 0.f);
          inputs[1].assign(m * ticl::TracksterPFNImage::kFeatures, 0.f);
          for (int64_t b = 0; b < m; ++b)
            image.fill(tracksters[rows_[start + b]], std::span<float>(inputs[0]).subspan(b * kImageSize, kImageSize));
          const auto out = session_->run(
              {"input", "input_tr_features"},
              inputs,
              {{m, kLayers, kClusters, ticl::TracksterPFNImage::kFeatures}, {m, ticl::TracksterPFNImage::kFeatures}},
              {"enreg_output"},
              m);
          energies_.insert(energies_.end(), out[0].begin(), out[0].begin() + m);
        }
      } else {
        auto& queue = event.queue();
        const uint32_t padded = (n + kDeviceBatch - 1) / kDeviceBatch * kDeviceBatch;
        auto input = cms::alpakatools::make_host_buffer<float[]>(queue, padded * kImageSize);
        std::fill(input.data(), input.data() + n * kImageSize, 0.f);
        for (uint32_t k = 0; k < n; ++k)
          image.fill(tracksters[rows_[k]], std::span<float>(input.data() + k * kImageSize, kImageSize));
        auto deviceInput = cms::alpakatools::make_device_buffer<float[]>(queue, padded * kImageSize);
        auto deviceOutput = cms::alpakatools::make_device_buffer<float[]>(queue, padded);
        hostOutput_.emplace(cms::alpakatools::make_host_buffer<float[]>(queue, padded));
        alpaka::memcpy(queue, deviceInput, input);
        {
          torch::QueueGuard guard(queue);
          for (uint32_t start = 0; start < padded; start += kDeviceBatch)
            forward(queue, deviceInput.data() + start * kImageSize, deviceOutput.data() + start);
        }
        alpaka::memcpy(queue, *hostOutput_, deviceOutput);
      }
    }

    void produce(device::Event& event, device::EventSetup const&) override {
      const float* energies = energies_.data();
      if constexpr (not kHost)
        energies = hostOutput_ ? hostOutput_->data() : nullptr;
      const auto& layerClusters = event.get(layerClustersToken_);
      auto output = event.get(trackstersToken_);
      for (std::size_t k = 0; k < rows_.size(); ++k)
        output[rows_[k]].setRegressedEnergy(energies[k]);
      for (auto& ts : output)
        if (ts.regressed_energy() == 0.f and ts.raw_energy() <= energyThreshold_ and isHGCal(ts, layerClusters))
          ts.setRegressedEnergy(ts.raw_energy());
      hostOutput_.reset();
      event.emplace(outputToken_, std::move(output));
    }

  private:
    // No layer cluster of ts is in the barrel.
    bool isHGCal(ticl::Trackster const& ts, std::vector<reco::CaloCluster> const& layerClusters) const {
      return std::none_of(ts.vertices().begin(), ts.vertices().end(), [&](unsigned int v) {
        return tools_.isBarrel(layerClusters[v].seed());
      });
    }

    // The model on kDeviceBatch images at input, on the device of the queue; the caller holds the QueueGuard.
    void forward(Queue& queue, float* input, float* output) {
      const auto options =
          ::torch::TensorOptions().dtype(::torch::kFloat).device(cms::torch::alpakatools::getDevice(queue));
      ::torch::NoGradGuard noGrad;
      auto in =
          ::torch::from_blob(input, {kDeviceBatch, kLayers, kClusters, ticl::TracksterPFNImage::kFeatures}, options);
      auto out = ::torch::from_blob(output, {kDeviceBatch, 1}, options);
      std::vector<::torch::IValue> args{in};
      out.copy_(model_->forward(args).toTensor());
    }

    const edm::EDGetTokenT<std::vector<ticl::Trackster>> trackstersToken_;
    const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClustersToken_;
    const edm::ESGetToken<TICLGeomHost, CaloGeometryRecord> ticlGeomToken_;
    const edm::EDPutTokenT<std::vector<ticl::Trackster>> outputToken_;
    const float energyThreshold_;
    std::optional<torch::AlpakaModel> model_;
    std::optional<cms::Ort::ONNXRuntime> session_;
    ticlgeom::Tools tools_;
    // from acquire() to produce(): the tracksters of the model and their energies, on the host backend and on a device
    std::vector<unsigned int> rows_;
    std::vector<float> energies_;
    std::optional<cms::alpakatools::host_buffer<float[]>> hostOutput_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(TracksterPFNRegressionProducer);
