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
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/Exception.h"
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

  // The PFN energy regression of the final tracksters of TICLInterpretationProducer with deferRegression: a copy of the
  // tracksters with the regressed energy of each row of regressionRows. A row with raw energy up to energyThreshold
  // keeps its raw energy. acquire() fills the images on the host and runs the model: onnxruntime on the host backend,
  // the TorchScript model on a device, in padded batches of batchSize.
  class TracksterPFNRegressionProducer : public stream::SynchronizingFixedQueueEDProducer<edm::stream::WatchRuns> {
    static constexpr bool kHost = std::is_same_v<Device, alpaka::DevCpu>;
    static constexpr int kOnnxBatch = 64;

  public:
    explicit TracksterPFNRegressionProducer(edm::ParameterSet const& config)
        : SynchronizingFixedQueueEDProducer(config),
          trackstersToken_{consumes(config.getParameter<edm::InputTag>("tracksters"))},
          rowsToken_{consumes(config.getParameter<edm::InputTag>("regressionRows"))},
          layerClustersToken_{consumes(config.getParameter<edm::InputTag>("layerClusters"))},
          ticlGeomToken_{esConsumes<TICLGeomHost, CaloGeometryRecord, edm::Transition::BeginRun>()},
          outputToken_{produces()},
          energyThreshold_{static_cast<float>(config.getParameter<double>("energyThreshold"))},
          nLayers_{config.getParameter<int>("nLayers")},
          nClusters_{config.getParameter<int>("nClusters")},
          batchSize_{config.getParameter<uint32_t>("batchSize")},
          warmupIterations_{config.getParameter<uint32_t>("warmupIterations")} {
      if (nLayers_ <= 0 or nClusters_ <= 0 or batchSize_ == 0)
        throw cms::Exception("Configuration") << "nLayers, nClusters and batchSize must be positive";
      if constexpr (kHost)
        session_.emplace(config.getParameter<edm::FileInPath>("onnxModel").fullPath());
      else
        model_.emplace(config.getParameter<edm::FileInPath>("regressionModel").fullPath());
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("tracksters", edm::InputTag("ticlTracksterInterpretations"));
      desc.add<edm::InputTag>("regressionRows", edm::InputTag("ticlTracksterInterpretations", "regressionRows"));
      desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"));
      desc.add<edm::FileInPath>("regressionModel", edm::FileInPath("RecoTICL/Inference/data/pfnEnergy/energy_v1.pt"))
          ->setComment("TorchScript model, on a device");
      desc.add<edm::FileInPath>("onnxModel",
                                edm::FileInPath("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx"))
          ->setComment("The same model for onnxruntime, on the host backend");
      desc.add<double>("energyThreshold", 2.5)->setComment("Max raw energy [GeV] that keeps the raw energy");
      desc.add<int>("nLayers", 50);
      desc.add<int>("nClusters", 10);
      desc.add<uint32_t>("batchSize", 512);
      desc.add<uint32_t>("warmupIterations", 3)->setComment("Inferences on empty inputs at the beginning of a stream");
      descriptions.addWithDefaultLabel(desc);
    }

    void beginStream(edm::StreamID, Queue queue) override {
      if constexpr (not kHost) {
        torch::QueueGuard guard(queue);
        model_->to(queue);
        if (warmupIterations_ > 0) {
          auto input = cms::alpakatools::make_device_buffer<float[]>(queue, batchSize_ * imageSize());
          auto output = cms::alpakatools::make_device_buffer<float[]>(queue, batchSize_);
          alpaka::memset(queue, input, 0);
          for (uint32_t i = 0; i < warmupIterations_; ++i)
            forward(queue, input.data(), output.data(), batchSize_);
          alpaka::wait(queue);
        }
      }
    }

    void beginRun(edm::Run const&, edm::EventSetup const& setup) override {
      tools_.setGeometry(setup.getData(ticlGeomToken_));
    }

    void acquire(device::Event const& event, device::EventSetup const&) override {
      const auto& tracksters = event.get(trackstersToken_);
      const auto& rows = event.get(rowsToken_);
      const auto& layerClusters = event.get(layerClustersToken_);
      if (rows.size() != tracksters.size())
        throw edm::Exception(edm::errors::LogicError) << "TracksterPFNRegressionProducer: " << rows.size()
                                                      << " regression rows for " << tracksters.size() << " tracksters.";

      // The first trackster of each row gives its input.
      const int nRows = rows.empty() ? 0 : *std::max_element(rows.begin(), rows.end()) + 1;
      std::vector<int> first(nRows, -1);
      for (unsigned int i = 0; i < rows.size(); ++i)
        if (rows[i] >= 0 and first[rows[i]] < 0)
          first[rows[i]] = static_cast<int>(i);
      rowEnergy_.assign(nRows, 0.f);
      modelRows_.clear();
      for (int r = 0; r < nRows; ++r) {
        const auto& ts = tracksters[first[r]];
        if (ts.raw_energy() > energyThreshold_)
          modelRows_.push_back(r);
        else
          rowEnergy_[r] = ts.raw_energy();
      }
      const auto n = static_cast<uint32_t>(modelRows_.size());
      if (n == 0)
        return;

      ticl::TracksterPFNImage image(layerClusters, tools_, nLayers_, nClusters_);
      const auto size = static_cast<std::size_t>(imageSize());
      if constexpr (kHost) {
        // onnxruntime in mini-batches, as TracksterInferenceByPFN: "input_tr_features" is not read by the model
        cms::Ort::FloatArrays inputs(2);
        for (uint32_t start = 0; start < n; start += kOnnxBatch) {
          const int64_t m = std::min<uint32_t>(kOnnxBatch, n - start);
          inputs[0].assign(m * size, 0.f);
          inputs[1].assign(m * ticl::TracksterPFNImage::kFeatures, 0.f);
          for (int64_t b = 0; b < m; ++b)
            image.fill(tracksters[first[modelRows_[start + b]]], std::span<float>(inputs[0]).subspan(b * size, size));
          const auto out = session_->run(
              {"input", "input_tr_features"},
              inputs,
              {{m, nLayers_, nClusters_, ticl::TracksterPFNImage::kFeatures}, {m, ticl::TracksterPFNImage::kFeatures}},
              {"enreg_output"},
              m);
          for (int64_t b = 0; b < m; ++b)
            rowEnergy_[modelRows_[start + b]] = out[0][b];
        }
      } else {
        auto& queue = event.queue();
        const uint32_t padded = (n + batchSize_ - 1) / batchSize_ * batchSize_;
        auto input = cms::alpakatools::make_host_buffer<float[]>(queue, padded * size);
        std::fill(input.data(), input.data() + n * size, 0.f);
        for (uint32_t k = 0; k < n; ++k)
          image.fill(tracksters[first[modelRows_[k]]], std::span<float>(input.data() + k * size, size));
        deviceInput_.emplace(cms::alpakatools::make_device_buffer<float[]>(queue, padded * size));
        deviceOutput_.emplace(cms::alpakatools::make_device_buffer<float[]>(queue, padded));
        energies_.emplace(cms::alpakatools::make_host_buffer<float[]>(queue, padded));
        alpaka::memcpy(queue, *deviceInput_, input);
        {
          torch::QueueGuard guard(queue);
          for (uint32_t start = 0; start < padded; start += batchSize_)
            forward(queue, deviceInput_->data() + start * size, deviceOutput_->data() + start, batchSize_);
        }
        alpaka::memcpy(queue, *energies_, *deviceOutput_);
      }
    }

    void produce(device::Event& event, device::EventSetup const&) override {
      if constexpr (not kHost) {
        if (energies_) {
          for (std::size_t k = 0; k < modelRows_.size(); ++k)
            rowEnergy_[modelRows_[k]] = energies_->data()[k];
        }
        deviceInput_.reset();
        deviceOutput_.reset();
        energies_.reset();
      }
      const auto& rows = event.get(rowsToken_);
      auto output = event.get(trackstersToken_);
      for (unsigned int i = 0; i < output.size(); ++i)
        if (rows[i] >= 0)
          output[i].setRegressedEnergy(rowEnergy_[rows[i]]);
      event.emplace(outputToken_, std::move(output));
    }

  private:
    int imageSize() const { return nLayers_ * nClusters_ * ticl::TracksterPFNImage::kFeatures; }

    // The model on batch images at input, on the device of the queue; the caller holds the QueueGuard.
    void forward(Queue& queue, float* input, float* output, uint32_t batch) {
      const auto options =
          ::torch::TensorOptions().dtype(::torch::kFloat).device(cms::torch::alpakatools::getDevice(queue));
      ::torch::NoGradGuard noGrad;
      const std::vector<int64_t> inputShape{batch, nLayers_, nClusters_, ticl::TracksterPFNImage::kFeatures};
      auto in = ::torch::from_blob(input, inputShape, options);
      auto out = ::torch::from_blob(output, {static_cast<int64_t>(batch), 1}, options);
      std::vector<::torch::IValue> args{in};
      out.copy_(model_->forward(args).toTensor());
    }

    const edm::EDGetTokenT<std::vector<ticl::Trackster>> trackstersToken_;
    const edm::EDGetTokenT<std::vector<int>> rowsToken_;
    const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClustersToken_;
    const edm::ESGetToken<TICLGeomHost, CaloGeometryRecord> ticlGeomToken_;
    const edm::EDPutTokenT<std::vector<ticl::Trackster>> outputToken_;
    const float energyThreshold_;
    const int nLayers_;
    const int nClusters_;
    const uint32_t batchSize_;
    const uint32_t warmupIterations_;
    std::optional<torch::AlpakaModel> model_;
    std::optional<cms::Ort::ONNXRuntime> session_;
    ticlgeom::Tools tools_;
    // from acquire() to produce(): the energy of each row, the rows of the model, and the buffers of the device
    std::vector<float> rowEnergy_;
    std::vector<int> modelRows_;
    std::optional<cms::alpakatools::device_buffer<Device, float[]>> deviceInput_;
    std::optional<cms::alpakatools::device_buffer<Device, float[]>> deviceOutput_;
    std::optional<cms::alpakatools::host_buffer<float[]>> energies_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(TracksterPFNRegressionProducer);
