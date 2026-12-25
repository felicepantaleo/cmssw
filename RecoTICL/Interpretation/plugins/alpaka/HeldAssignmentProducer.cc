#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/Common/interface/Ref.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/FileInPath.h"
#include "Geometry/HGCalCommonData/interface/HGCalDDDConstants.h"
#include "Geometry/Records/interface/IdealGeometryRecord.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/FixedQueueEDProducer.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "PhysicsTools/PyTorch/interface/TorchInterface.h"
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/AlpakaModel.h"
#include "PhysicsTools/PyTorchAlpaka/interface/alpaka/QueueGuard.h"
#include "RecoTICL/Common/interface/TICLUtils.h"
#include "RecoTICL/Interpretation/interface/HeldAssignment.h"
#include "RecoTICL/Interpretation/interface/TrackImpact.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // Moves of held layer clusters between the candidates of TICLCandidateArbitrationProducer. The features of the pairs
  // (held layer cluster, candidate) are built on the host; the network runs on the device and the queue of the stream.
  // Products: the layer cluster, the destination candidate and the confidence of each move, in increasing order of
  // layer cluster, and the signature of the candidates (ticl::heldAssignment::appendCandidateSignature).
  class HeldAssignmentProducer : public stream::FixedQueueEDProducer<edm::stream::WatchRuns> {
  public:
    explicit HeldAssignmentProducer(edm::ParameterSet const& config)
        : FixedQueueEDProducer<edm::stream::WatchRuns>(config),
          layerClustersToken_{consumes(config.getParameter<edm::InputTag>("layerClusters"))},
          timesToken_{consumes(config.getParameter<edm::InputTag>("layerClusterTimes"))},
          candidatesToken_{consumes(config.getParameter<edm::InputTag>("candidates"))},
          trackstersToken_{consumes(config.getParameter<edm::InputTag>("tracksters"))},
          fieldToken_{esConsumes()},
          propagatorToken_{esConsumes(edm::ESInputTag("", config.getParameter<std::string>("propagator")))},
          constantsToken_{esConsumes<edm::Transition::BeginRun>(edm::ESInputTag("", "HGCalEESensitive"))},
          layerClusterPutToken_{produces("layerCluster")},
          candidatePutToken_{produces("candidate")},
          confidencePutToken_{produces("confidence")},
          signaturePutToken_{produces("candidateSignature")},
          minConfidence_{config.getParameter<double>("minConfidence")},
          model_{config.getParameter<edm::FileInPath>("model").fullPath()} {}

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"));
      desc.add<edm::InputTag>("layerClusterTimes", edm::InputTag("hgcalMergeLayerClusters", "timeLayerCluster"));
      desc.add<edm::InputTag>("candidates", edm::InputTag("ticlCandidateBeforeMoves"))
          ->setComment("Candidates of TICLCandidateArbitrationProducer with candidate tracksters, before any move.");
      desc.add<edm::InputTag>("tracksters", edm::InputTag("ticlTracksterInterpretations"))
          ->setComment("Final tracksters.");
      desc.add<std::string>("propagator", "PropagatorWithMaterial");
      desc.add<edm::FileInPath>("model",
                                edm::FileInPath("RecoTICL/Interpretation/data/heldAssignment/heldAssignment_s1.pt"))
          ->setComment("TorchScript file of test/exportHeldAssignmentToTorchScript.py.");
      desc.add<double>("minConfidence", 0.5)
          ->setComment("Smallest probability of the destination candidate for a move; 0: no threshold.");
      descriptions.addWithDefaultLabel(desc);
    }

    void beginStream(edm::StreamID, Queue queue) override {
      torch::QueueGuard guard(queue);
      model_.to(queue);
    }

    void beginRun(edm::Run const&, edm::EventSetup const& setup) override {
      frontDisks_ = ::ticl::utils::buildHGCalFirstDisks(setup.getData(constantsToken_));
    }

    void produce(device::Event& event, device::EventSetup const& setup) override {
      using namespace ::ticl::heldAssignment;
      std::vector<unsigned int> signature;
      const auto inputs = readInputs(event, setup, signature);
      const Features features(inputs);
      const auto nHeld = features.heldLayerClusters().size();

      std::vector<Move> moves;
      if (nHeld > 0) {
        torch::QueueGuard guard(event.queue());
        // No run-time optimisation of the graph: the number of pairs changes with each pass.
        const ::torch::jit::GraphOptimizerEnabledGuard noRunTimeOptimisation(false);
        const auto device = model_.device();
        Batch batch;
        for (std::size_t first = 0, last = 0; first < nHeld; first = last) {
          last = features.fill(first, kMaxPairs, batch);
          if (batch.group.empty())
            continue;
          const auto nPairs = static_cast<int64_t>(batch.group.size());
          const auto nGroups = static_cast<int64_t>(batch.layerCluster.size());
          // The host tensors are views of the batch.
          std::vector<::torch::IValue> in;
          in.emplace_back(
              ::torch::from_blob(batch.features.data(), {nPairs, static_cast<int64_t>(kFeatures)}, ::torch::kFloat)
                  .to(device));
          in.emplace_back(::torch::from_blob(batch.group.data(), {nPairs}, ::torch::kLong).to(device));
          in.emplace_back(nGroups);
          const auto out = model_.forward(in).toTuple();
          const auto pair = out->elements()[0].toTensor().to(::torch::kCPU).contiguous();
          const auto none = out->elements()[1].toTensor().to(::torch::kCPU).contiguous();
          if (pair.numel() != nPairs || none.numel() != nGroups)
            throw cms::Exception("HeldAssignmentProducer") << "the model gave tensors of the wrong size";
          features.selectMoves(batch,
                               std::span(pair.data_ptr<float>(), nPairs),
                               std::span(none.data_ptr<float>(), nGroups),
                               minConfidence_,
                               moves);
        }
      }

      std::vector<int> layerCluster, candidate;
      std::vector<float> confidence;
      layerCluster.reserve(moves.size());
      candidate.reserve(moves.size());
      confidence.reserve(moves.size());
      for (auto const& move : moves) {
        layerCluster.push_back(move.layerCluster);
        candidate.push_back(move.candidate);
        confidence.push_back(move.confidence);
      }
      event.emplace(layerClusterPutToken_, std::move(layerCluster));
      event.emplace(candidatePutToken_, std::move(candidate));
      event.emplace(confidencePutToken_, std::move(confidence));
      event.emplace(signaturePutToken_, std::move(signature));
    }

  private:
    // Acceptance of the tracks that give the axis of their candidate.
    static constexpr double kMinTrackAbsEta = 1.2;
    static constexpr double kMaxTrackAbsEta = 3.5;
    static constexpr double kMinTrackPt = 0.5;  // GeV
    // Largest number of pairs per forward pass: it limits the device memory. A layer cluster with more pairs has a pass
    // of its own.
    static constexpr std::size_t kMaxPairs = 2048;

    // The state of the event with a mantissa of 14 bits, and the signature of the candidates.
    ::ticl::heldAssignment::Inputs readInputs(device::Event const& event,
                                              device::EventSetup const& setup,
                                              std::vector<unsigned int>& signature) const {
      using ::ticl::heldAssignment::reducedPrecision;
      ::ticl::heldAssignment::Inputs in;

      const auto layerClusters = event.getHandle(layerClustersToken_);
      auto const& times = event.get(timesToken_);
      auto const& tracksters = event.get(trackstersToken_);
      const auto nClusters = layerClusters->size();
      in.layerClusters.reserve(nClusters);
      for (std::size_t lc = 0; lc < nClusters; ++lc) {
        auto const& cluster = (*layerClusters)[lc];
        const auto det = cluster.seed().det();
        const bool silicon = det == DetId::HGCalEE || det == DetId::HGCalHSi;
        auto const& time = times[edm::Ref<std::vector<reco::CaloCluster>>(layerClusters, lc)];
        in.layerClusters.push_back({.energy = reducedPrecision(cluster.energy()),
                                    .x = reducedPrecision(cluster.x()),
                                    .y = reducedPrecision(cluster.y()),
                                    .z = reducedPrecision(cluster.z()),
                                    .time = reducedPrecision(time.first),
                                    .timeError = reducedPrecision(time.second),
                                    .cells = static_cast<int>(cluster.hitsAndFractions().size()),
                                    .hadronic = det != DetId::HGCalEE,
                                    .silicon = silicon,
                                    // a silicon layer cluster with one cell is not usable
                                    .usable = cluster.size() > 1 || !silicon});
      }

      in.tracksters.reserve(tracksters.size());
      for (auto const& t : tracksters) {
        using Type = ::ticl::Trackster::ParticleType;
        for (const auto v : t.vertices()) {
          if (v >= nClusters)
            throw cms::Exception("LogicError") << "HeldAssignmentProducer: the trackster " << in.tracksters.size()
                                               << " holds the layer cluster " << v << " of " << nClusters;
          if (auto& trackster = in.layerClusters[v].trackster; trackster < 0)
            trackster = static_cast<int>(in.tracksters.size());
        }
        in.tracksters.push_back(
            {.rawEnergy = reducedPrecision(t.raw_energy()),
             .rawEmEnergy = reducedPrecision(t.raw_em_energy()),
             .x = reducedPrecision(t.barycenter().x()),
             .y = reducedPrecision(t.barycenter().y()),
             .z = reducedPrecision(t.barycenter().z()),
             .emProbability = reducedPrecision(t.id_probability(Type::photon) + t.id_probability(Type::electron) +
                                               t.id_probability(Type::neutral_pion)),
             .hadProbability =
                 reducedPrecision(t.id_probability(Type::charged_hadron) + t.id_probability(Type::neutral_hadron))});
      }

      auto const& field = setup.getData(fieldToken_);
      auto const& propagator = setup.getData(propagatorToken_);
      auto const& candidates = event.get(candidatesToken_);
      in.candidates.reserve(candidates.size());
      for (std::size_t c = 0; c < candidates.size(); ++c) {
        auto const& candidate = candidates[c];
        auto const& trackPtr = candidate.trackPtr();
        const bool hasTrack = trackPtr.isNonnull();
        auto& input = in.candidates.emplace_back();
        input.energy = reducedPrecision(candidate.energy());
        input.pt = reducedPrecision(candidate.pt());
        input.pdgId = candidate.pdgId();
        input.hasTrack = hasTrack;
        if (hasTrack && trackPtr->pt() >= kMinTrackPt && std::abs(trackPtr->eta()) >= kMinTrackAbsEta &&
            std::abs(trackPtr->eta()) <= kMaxTrackAbsEta) {
          const auto impact = ::ticl::propagateToHGCalFront(*trackPtr, &field, propagator, frontDisks_);
          if (impact.valid) {
            input.hasImpact = true;
            input.trackP = reducedPrecision(trackPtr->p());
            input.trackPError = reducedPrecision(trackPtr->qoverpError() * trackPtr->p());
            input.trackX = reducedPrecision(impact.position.x());
            input.trackY = reducedPrecision(impact.position.y());
            input.trackZ = reducedPrecision(impact.position.z());
            input.trackDxDz = reducedPrecision(impact.direction.x() / impact.direction.z());
            input.trackDyDz = reducedPrecision(impact.direction.y() / impact.direction.z());
          }
        }
        // The fraction of each layer cluster in the tracksters of the candidate.
        std::map<uint32_t, float> fractions;
        for (auto const& t : candidate.tracksters())
          if (t.isNonnull())
            for (std::size_t k = 0; k < t->vertices().size(); ++k)
              fractions[t->vertices(k)] += 1.f / std::max(1.f, static_cast<float>(t->vertex_multiplicity(k)));
        for (auto const& [lc, fraction] : fractions)
          in.holders.push_back({static_cast<int>(c), static_cast<int>(lc), reducedPrecision(std::min(1.f, fraction))});
        ::ticl::heldAssignment::appendCandidateSignature(
            hasTrack ? static_cast<int>(trackPtr.key()) : -1, fractions, signature);
      }
      return in;
    }

    const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClustersToken_;
    const edm::EDGetTokenT<edm::ValueMap<std::pair<float, float>>> timesToken_;
    const edm::EDGetTokenT<std::vector<TICLCandidate>> candidatesToken_;
    const edm::EDGetTokenT<std::vector<::ticl::Trackster>> trackstersToken_;
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> fieldToken_;
    const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorToken_;
    const edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord> constantsToken_;
    const edm::EDPutTokenT<std::vector<int>> layerClusterPutToken_, candidatePutToken_;
    const edm::EDPutTokenT<std::vector<float>> confidencePutToken_;
    const edm::EDPutTokenT<std::vector<unsigned int>> signaturePutToken_;
    const double minConfidence_;
    torch::AlpakaModel model_;
    std::array<std::unique_ptr<GeomDet>, 2> frontDisks_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
DEFINE_FWK_ALPAKA_MODULE(HeldAssignmentProducer);
