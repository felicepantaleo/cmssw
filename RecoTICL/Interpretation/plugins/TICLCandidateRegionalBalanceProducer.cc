// Regional Jet+Track balance of the TICL candidates. A final trackster is a region when the first vertex is valid,
// the first track that points to it is a jet member, and its jet-member tracks with |dz| < maxDz to the vertex have a
// pT sum of at least minPVTrackPt. The charged candidates of a region do not change. A neutral candidate with
// candidate tracksters within neutralDR of the barycenter of a region (the nearest one) goes into that region and is
// removed. Each region gives one neutral hadron (pdgId 130) with the energy max(0, E_calo - sum R(p) p) along the
// raw-energy-weighted position of the region: E_calo is the raw energy of the candidate tracksters of the region plus
// the dropped energy of the final trackster, and R(p) p = (expectedDepositResponse + expectedDepositLogSlope ln p) p
// for each jet-member track of the region. The muon products follow the output candidates. With an empty vertices tag
// the output is a copy of the input.

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/MuonReco/interface/Muon.h"
#include "DataFormats/MuonReco/interface/MuonFwd.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "DataFormats/VertexReco/interface/VertexFwd.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"
#include "RecoTICL/Interpretation/interface/RegionalBalance.h"

using namespace ticl;

class TICLCandidateRegionalBalanceProducer : public edm::global::EDProducer<> {
public:
  explicit TICLCandidateRegionalBalanceProducer(const edm::ParameterSet &ps);

  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

  void produce(edm::StreamID, edm::Event &evt, const edm::EventSetup &) const override;

private:
  // The output candidates and, for each of them, the index of its input candidate (-1 for a regional neutral).
  struct Output {
    std::vector<TICLCandidate> candidates;
    std::vector<int> source;
  };
  Output balance(const edm::Event &evt,
                 const std::vector<TICLCandidate> &candidates,
                 const edm::Handle<std::vector<Trackster>> &candidateTracksters_h) const;

  const edm::EDGetTokenT<std::vector<TICLCandidate>> candidates_token_;
  const edm::EDGetTokenT<std::vector<Trackster>> candidateTracksters_token_;
  const edm::EDGetTokenT<edm::ValueMap<reco::MuonRef>> muons_token_;
  const edm::EDGetTokenT<std::vector<int>> muonTrackType_token_;
  const edm::EDGetTokenT<std::vector<float>> energyBeforeMuon_token_;
  const bool copyOnly_;
  const edm::EDGetTokenT<std::vector<Trackster>> finals_token_;
  const edm::EDGetTokenT<std::vector<int>> trackToTrackster_token_;
  const edm::EDGetTokenT<std::vector<int>> trackMode_token_;
  const edm::EDGetTokenT<std::vector<int>> neutralIdx_token_;
  const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClusters_token_;
  const edm::EDGetTokenT<reco::VertexCollection> vertices_token_;
  const double minPVTrackPt_;
  const double maxDz_;
  const double neutralDR_;
  const double expectedDepositResponse_;
  const double expectedDepositLogSlope_;
};

namespace {
  edm::InputTag instanceTag(const edm::ParameterSet &ps, const std::string &name, const std::string &instance) {
    const auto &tag = ps.getParameter<edm::InputTag>(name);
    return edm::InputTag(tag.label(), instance, tag.process());
  }
}  // namespace

TICLCandidateRegionalBalanceProducer::TICLCandidateRegionalBalanceProducer(const edm::ParameterSet &ps)
    : candidates_token_(consumes(ps.getParameter<edm::InputTag>("candidates"))),
      candidateTracksters_token_(consumes(ps.getParameter<edm::InputTag>("candidates"))),
      muons_token_(consumes(instanceTag(ps, "candidates", "muons"))),
      muonTrackType_token_(consumes(instanceTag(ps, "candidates", "muonTrackType"))),
      energyBeforeMuon_token_(consumes(instanceTag(ps, "candidates", "energyBeforeMuon"))),
      copyOnly_(ps.getParameter<edm::InputTag>("vertices").label().empty()),
      finals_token_(copyOnly_ ? edm::EDGetTokenT<std::vector<Trackster>>()
                              : consumes<std::vector<Trackster>>(ps.getParameter<edm::InputTag>("interpretations"))),
      trackToTrackster_token_(copyOnly_
                                  ? edm::EDGetTokenT<std::vector<int>>()
                                  : consumes<std::vector<int>>(instanceTag(ps, "interpretations", "trackToTrackster"))),
      trackMode_token_(copyOnly_ ? edm::EDGetTokenT<std::vector<int>>()
                                 : consumes<std::vector<int>>(instanceTag(ps, "interpretations", "trackMode"))),
      neutralIdx_token_(copyOnly_ ? edm::EDGetTokenT<std::vector<int>>()
                                  : consumes<std::vector<int>>(instanceTag(ps, "interpretations", "neutralIdx"))),
      layerClusters_token_(
          copyOnly_ ? edm::EDGetTokenT<std::vector<reco::CaloCluster>>()
                    : consumes<std::vector<reco::CaloCluster>>(ps.getParameter<edm::InputTag>("layerClusters"))),
      vertices_token_(copyOnly_ ? edm::EDGetTokenT<reco::VertexCollection>()
                                : consumes<reco::VertexCollection>(ps.getParameter<edm::InputTag>("vertices"))),
      minPVTrackPt_(ps.getParameter<double>("minPVTrackPt")),
      maxDz_(ps.getParameter<double>("maxDz")),
      neutralDR_(ps.getParameter<double>("neutralDR")),
      expectedDepositResponse_(ps.getParameter<double>("expectedDepositResponse")),
      expectedDepositLogSlope_(ps.getParameter<double>("expectedDepositLogSlope")) {
  produces<std::vector<TICLCandidate>>();
  produces<edm::ValueMap<reco::MuonRef>>("muons");
  produces<std::vector<int>>("muonTrackType");
  produces<std::vector<float>>("energyBeforeMuon");
}

TICLCandidateRegionalBalanceProducer::Output TICLCandidateRegionalBalanceProducer::balance(
    const edm::Event &evt,
    const std::vector<TICLCandidate> &candidates,
    const edm::Handle<std::vector<Trackster>> &candidateTracksters_h) const {
  const auto &finals = evt.get(finals_token_);
  const auto &trackToTrackster = evt.get(trackToTrackster_token_);
  const auto &trackMode = evt.get(trackMode_token_);
  const auto &layerClusters = evt.get(layerClusters_token_);
  const auto &vertices = evt.get(vertices_token_);

  // The candidate tracksters of a candidate: its trackster pointers into the trackster product of the candidates.
  auto ownTracksters = [&](const TICLCandidate &c) {
    std::vector<edm::Ptr<Trackster>> own;
    for (auto const &t : c.tracksters())
      if (t.isNonnull() && t.id() == candidateTracksters_h.id())
        own.push_back(t);
    return own;
  };
  auto finalOfTrack = [&](const TICLCandidate &c) -> int {
    auto const tk = c.trackPtr();
    if (tk.isNull() || tk.key() >= trackToTrackster.size())
      return -1;
    const int t = trackToTrackster[tk.key()];
    return t >= 0 && static_cast<std::size_t>(t) < finals.size() ? t : -1;
  };
  auto jetMember = [&](const TICLCandidate &c) {
    auto const tk = c.trackPtr();
    return tk.isNonnull() && tk.key() < trackMode.size() &&
           trackMode[tk.key()] == static_cast<int>(TrackMode::kJetMember);
  };

  // Gate: the pT sum of the jet-member tracks from the first vertex, per final trackster.
  const bool vertexValid = !vertices.empty() && !vertices.front().isFake();
  std::vector<double> pvTrackPt(finals.size(), 0.);
  if (vertexValid)
    for (auto const &c : candidates) {
      const int t = finalOfTrack(c);
      if (c.charge() == 0 || t < 0 || !jetMember(c))
        continue;
      if (std::abs(c.trackPtr()->dz(vertices.front().position())) < maxDz_)
        pvTrackPt[t] += c.trackPtr()->pt();
    }
  const auto passing =
      passingRegions(referenceTrackModes(finals.size(), trackToTrackster, trackMode, evt.get(neutralIdx_token_)),
                     pvTrackPt,
                     minPVTrackPt_,
                     vertexValid);

  std::vector<float> candidateSums(layerClusters.size(), 0.f);
  for (auto const &c : candidates)
    for (auto const &t : ownTracksters(c))
      addLayerClusterFractions(*t, candidateSums);
  const auto dropped = droppedEnergies(finals, layerClusters, candidateSums);

  Output out;
  std::vector<RegionEnergy> regions(finals.size());
  std::vector<std::vector<edm::Ptr<Trackster>>> regionTracksters(finals.size());
  auto addTracksters = [&](int region, const std::vector<edm::Ptr<Trackster>> &own) {
    for (auto const &t : own) {
      regions[region].addCalo(*t);
      auto &list = regionTracksters[region];
      if (std::find(list.begin(), list.end(), t) == list.end())
        list.push_back(t);
    }
  };
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    auto const &c = candidates[i];
    const auto own = ownTracksters(c);
    const int tf = finalOfTrack(c);
    if (c.charge() != 0 && jetMember(c) && !own.empty() && tf >= 0 && passing[tf]) {
      addTracksters(tf, own);
      const double p = c.trackPtr()->p();
      regions[tf].eTrack += regionalExpectedDeposit(p, expectedDepositResponse_, expectedDepositLogSlope_);
    } else if (c.charge() == 0 && !own.empty()) {
      const int region = nearestPassingRegion(finals, passing, c.eta(), c.phi(), neutralDR_);
      if (region >= 0) {
        addTracksters(region, own);
        continue;
      }
    }
    out.candidates.push_back(c);
    out.source.push_back(static_cast<int>(i));
  }
  for (std::size_t t = 0; t < finals.size(); ++t) {
    if (!passing[t])
      continue;
    auto const &b = finals[t].barycenter();
    regions[t].addCalo(dropped[t], b.x(), b.y(), b.z());
    const auto p4 = regionalNeutralP4(regions[t]);
    if (!p4)
      continue;
    TICLCandidate neutral(0, *p4);
    neutral.setPdgId(130);
    neutral.setRawEnergy(regions[t].eCalo);
    for (auto const &ts : regionTracksters[t])
      neutral.appendTrackster(ts);
    out.candidates.push_back(neutral);
    out.source.push_back(-1);
  }
  return out;
}

void TICLCandidateRegionalBalanceProducer::produce(edm::StreamID, edm::Event &evt, const edm::EventSetup &) const {
  const auto candidates_h = evt.getHandle(candidates_token_);
  const auto &candidates = *candidates_h;
  const auto &muons = evt.get(muons_token_);
  const auto &muonTrackType = evt.get(muonTrackType_token_);
  const auto &energyBeforeMuon = evt.get(energyBeforeMuon_token_);
  if (muonTrackType.size() != candidates.size() || energyBeforeMuon.size() != candidates.size())
    throw cms::Exception("LogicError") << "TICLCandidateRegionalBalanceProducer: " << candidates.size()
                                       << " candidates but " << muonTrackType.size() << " muon track types and "
                                       << energyBeforeMuon.size() << " energies before the muon kinematics";

  Output out;
  if (copyOnly_) {
    out.candidates = candidates;
    out.source.resize(candidates.size());
    std::iota(out.source.begin(), out.source.end(), 0);
  } else {
    out = balance(evt, candidates, evt.getHandle(candidateTracksters_token_));
  }

  std::vector<reco::MuonRef> outMuons;
  auto outTrackType = std::make_unique<std::vector<int>>();
  auto outEnergyBeforeMuon = std::make_unique<std::vector<float>>();
  outMuons.reserve(out.source.size());
  outTrackType->reserve(out.source.size());
  outEnergyBeforeMuon->reserve(out.source.size());
  for (std::size_t i = 0; i < out.source.size(); ++i) {
    const int s = out.source[i];
    outMuons.push_back(s >= 0 ? muons.get(candidates_h.id(), s) : reco::MuonRef());
    outTrackType->push_back(s >= 0 ? muonTrackType[s] : -1);
    outEnergyBeforeMuon->push_back(s >= 0 ? energyBeforeMuon[s] : out.candidates[i].energy());
  }
  const auto out_h = evt.put(std::make_unique<std::vector<TICLCandidate>>(std::move(out.candidates)));
  auto muonMap = std::make_unique<edm::ValueMap<reco::MuonRef>>();
  edm::ValueMap<reco::MuonRef>::Filler filler(*muonMap);
  filler.insert(out_h, outMuons.begin(), outMuons.end());
  filler.fill();
  evt.put(std::move(muonMap), "muons");
  evt.put(std::move(outTrackType), "muonTrackType");
  evt.put(std::move(outEnergyBeforeMuon), "energyBeforeMuon");
}

void TICLCandidateRegionalBalanceProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("candidates", edm::InputTag("ticlCandidate"))
      ->setComment(
          "TICL candidates with their trackster product and their muon products (muons, muonTrackType, "
          "energyBeforeMuon) under the same label.");
  desc.add<edm::InputTag>("interpretations", edm::InputTag("ticlTracksterInterpretations"))
      ->setComment("Final tracksters; their trackToTrackster, trackMode and neutralIdx maps under the same label.");
  desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"));
  desc.add<edm::InputTag>("vertices", edm::InputTag("offlinePrimaryVertices4D"))
      ->setComment("The first vertex is the vertex of the gate. Empty: the output is a copy of the input.");
  desc.add<double>("minPVTrackPt", 20.)
      ->setComment("Minimum pT sum [GeV] of the jet-member tracks from the vertex of a region.");
  desc.add<double>("maxDz", 0.2)->setComment("Maximum |dz| [cm] of a track from the vertex.");
  desc.add<double>("neutralDR", 0.2)
      ->setComment("A neutral candidate within this dR of the barycenter of a region goes into the region.");
  desc.add<double>("expectedDepositResponse", 0.2041)
      ->setComment("Response of the expected raw deposit (response + logSlope ln p) p of a track.");
  desc.add<double>("expectedDepositLogSlope", 0.0915)
      ->setComment("Log slope of the expected raw deposit (response + logSlope ln p) p of a track.");
  descriptions.add("ticlCandidateRegionalBalanceProducer", desc);
}

DEFINE_FWK_MODULE(TICLCandidateRegionalBalanceProducer);
