// Regional Jet+Track balance of the TICL candidates. A final trackster is a region when the first vertex is valid,
// the first track that points to it is a jet member, and its jet-member tracks with |dz| < maxDz to the vertex have a
// pT sum of at least minPVTrackPt. The charged candidates of a region do not change. A neutral candidate with
// candidate tracksters within neutralDR of the barycenter of a region (the nearest one) goes into that region and is
// removed. Each region gives one neutral hadron (pdgId 130) with the energy max(0, E_calo - sum R(p) p) along the
// raw-energy-weighted position of the region: E_calo is the raw energy of the candidate tracksters of the region plus
// the dropped energy of the final trackster, and R(p) p = (expectedDepositResponse + expectedDepositLogSlope ln p) p
// for each jet-member track of the region. The muon products follow the output candidates. With an empty vertices tag
// the output is a copy of the input.
// With a regions tag, the regions are the jet regions of a TracksterLinksProducer with the CLUEstering2D linking, whose
// inputs are regionMembers, with the same regionCoordinates and regionMaxDistance. E_calo of a region is the raw energy
// of its member tracksters. The track of a charged candidate joins the region of the nearest point of a region within
// regionMaxDistance of its HGCAL impact, and R(p) p of every such track is subtracted. A region passes when its E_calo
// is positive and its jet-member tracks with |dz| < maxDz to the first vertex have a pT sum of at least minPVTrackPt.
// A neutral candidate goes into a passing region, and is removed, when the region holds more than half of the
// layer-cluster energy of its candidate tracksters. The charged candidates do not change.

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/Common/interface/MultiSpan.h"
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
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Geometry/HGCalCommonData/interface/HGCalDDDConstants.h"
#include "Geometry/Records/interface/IdealGeometryRecord.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"
#include "RecoTICL/Linking/interface/JetRegionPoints.h"
#include "RecoTICL/Interpretation/interface/RegionalBalance.h"

using namespace ticl;

class TICLCandidateRegionalBalanceProducer : public edm::global::EDProducer<> {
public:
  explicit TICLCandidateRegionalBalanceProducer(const edm::ParameterSet &ps);

  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

  void produce(edm::StreamID, edm::Event &evt, const edm::EventSetup &es) const override;

private:
  // The output candidates and, for each of them, the index of its input candidate (-1 for a regional neutral).
  struct Output {
    std::vector<TICLCandidate> candidates;
    std::vector<int> source;
  };
  Output balance(const edm::Event &evt,
                 const std::vector<TICLCandidate> &candidates,
                 const edm::Handle<std::vector<Trackster>> &candidateTracksters_h) const;
  Output regionBalance(const edm::Event &evt,
                       const edm::EventSetup &es,
                       const std::vector<TICLCandidate> &candidates,
                       const edm::Handle<std::vector<Trackster>> &candidateTracksters_h) const;
  // Momentum for the expected deposit of the track of a charged candidate (useCorrectedTrackMomentum_).
  double depositMomentum(const TICLCandidate &c) const;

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
  // The expected deposit of a corrected unreliable track uses the candidate momentum.
  const bool useCorrectedTrackMomentum_;
  const bool jetRegions_;
  const edm::EDGetTokenT<std::vector<std::vector<unsigned int>>> regions_token_;
  std::vector<edm::EDGetTokenT<std::vector<Trackster>>> regionMembers_tokens_;
  const edm::EDGetTokenT<std::vector<float>> impactEta_token_;
  const edm::EDGetTokenT<std::vector<float>> impactPhi_token_;
  const bool face_;
  const double regionMaxDistance_;
  const edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord> hgcons_token_;
};

namespace {
  edm::InputTag instanceTag(const edm::ParameterSet &ps, const std::string &name, const std::string &instance) {
    const auto &tag = ps.getParameter<edm::InputTag>(name);
    return edm::InputTag(tag.label(), instance, tag.process());
  }
  bool faceOf(const std::string &coordinates) {
    if (coordinates == "etaPhi")
      return false;
    if (coordinates == "face")
      return true;
    throw cms::Exception("Configuration")
        << "TICLCandidateRegionalBalanceProducer: unknown regionCoordinates " << coordinates;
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
      expectedDepositLogSlope_(ps.getParameter<double>("expectedDepositLogSlope")),
      useCorrectedTrackMomentum_(ps.getParameter<bool>("useCorrectedTrackMomentum")),
      jetRegions_(!copyOnly_ && !ps.getParameter<edm::InputTag>("regions").label().empty()),
      regions_token_(jetRegions_ ? consumes<std::vector<std::vector<unsigned int>>>(
                                       instanceTag(ps, "regions", "linkedTracksterIdToInputTracksterId"))
                                 : edm::EDGetTokenT<std::vector<std::vector<unsigned int>>>()),
      impactEta_token_(jetRegions_ ? consumes<std::vector<float>>(instanceTag(ps, "interpretations", "trackImpactEta"))
                                   : edm::EDGetTokenT<std::vector<float>>()),
      impactPhi_token_(jetRegions_ ? consumes<std::vector<float>>(instanceTag(ps, "interpretations", "trackImpactPhi"))
                                   : edm::EDGetTokenT<std::vector<float>>()),
      face_(faceOf(ps.getParameter<std::string>("regionCoordinates"))),
      regionMaxDistance_(ps.getParameter<double>("regionMaxDistance")),
      hgcons_token_(jetRegions_ && face_
                        ? esConsumes<HGCalDDDConstants, IdealGeometryRecord>(edm::ESInputTag("", "HGCalEESensitive"))
                        : edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord>()) {
  if (jetRegions_) {
    for (auto const &tag : ps.getParameter<std::vector<edm::InputTag>>("regionMembers"))
      regionMembers_tokens_.push_back(consumes<std::vector<Trackster>>(tag));
    if (!(regionMaxDistance_ > 0.))
      throw cms::Exception("Configuration")
          << "TICLCandidateRegionalBalanceProducer: regionMaxDistance must be positive";
  }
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
      const double p = depositMomentum(c);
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

double TICLCandidateRegionalBalanceProducer::depositMomentum(const TICLCandidate &c) const {
  // The relative margin keeps the float rounding of the candidate four-momentum out of the test.
  constexpr double kMinRelativeDifference = 1e-4;
  const double pTrack = c.trackPtr()->p();
  if (useCorrectedTrackMomentum_ && std::abs(c.pdgId()) == 211 && c.p() < (1. - kMinRelativeDifference) * pTrack)
    return c.p();
  return pTrack;
}

TICLCandidateRegionalBalanceProducer::Output TICLCandidateRegionalBalanceProducer::regionBalance(
    const edm::Event &evt,
    const edm::EventSetup &es,
    const std::vector<TICLCandidate> &candidates,
    const edm::Handle<std::vector<Trackster>> &candidateTracksters_h) const {
  const auto &trackMode = evt.get(trackMode_token_);
  const auto &layerClusters = evt.get(layerClusters_token_);
  const auto &vertices = evt.get(vertices_token_);
  const auto &impactEta = evt.get(impactEta_token_);
  const auto &impactPhi = evt.get(impactPhi_token_);
  const auto &regionLinks = evt.get(regions_token_);
  edm::MultiSpan<Trackster> members;
  for (auto const &token : regionMembers_tokens_)
    members.add(evt.get(token));
  const double zFace = face_ ? es.getData(hgcons_token_).waferZ(1, true) : 0.;
  const bool vertexValid = !vertices.empty() && !vertices.front().isFake();

  // The region of each member trackster, then per side the points of the regions and the region of each layer cluster
  // (the first region in the order of the points).
  std::vector<int> memberRegion(members.size(), -1);
  for (std::size_t r = 0; r < regionLinks.size(); ++r)
    for (auto i : regionLinks[r]) {
      if (i >= members.size())
        throw cms::Exception("LogicError")
            << "TICLCandidateRegionalBalanceProducer: region member " << i << " of " << members.size() << " tracksters";
      memberRegion[i] = static_cast<int>(r);
    }
  const auto points = jetRegionPoints(members, layerClusters.size(), face_, zFace);
  std::vector<RegionEnergy> regions(regionLinks.size());
  std::vector<int> lcRegion(layerClusters.size(), -1);
  std::array<std::vector<int>, 2> pointRegion;
  std::array<std::vector<char>, 2> inRegion;
  for (int side = 0; side < 2; ++side) {
    auto const &index = points.index[side];
    pointRegion[side].assign(index.size(), -1);
    inRegion[side].assign(index.size(), 0);
    for (std::size_t i = 0; i < index.size(); ++i) {
      const int j = memberRegion[index[i]];
      if (j < 0)
        continue;
      pointRegion[side][i] = j;
      inRegion[side][i] = 1;
      regions[j].addCalo(members[index[i]]);
      for (auto lc : members[index[i]].vertices())
        if (lc < layerClusters.size() && lcRegion[lc] < 0)
          lcRegion[lc] = j;
    }
  }
  const std::array<NearestPointGrid, 2> grids{
      NearestPointGrid(points.c1[0], points.c2[0], inRegion[0], regionMaxDistance_, !face_),
      NearestPointGrid(points.c1[1], points.c2[1], inRegion[1], regionMaxDistance_, !face_)};

  // The tracks of the charged candidates: the expected deposits and the gate.
  std::vector<double> pvTrackPt(regions.size(), 0.);
  for (auto const &c : candidates) {
    auto const tk = c.trackPtr();
    if (c.charge() == 0 || tk.isNull() || tk.key() >= impactEta.size() || !std::isfinite(impactEta[tk.key()]))
      continue;
    const double eta = impactEta[tk.key()];
    const double phi = impactPhi[tk.key()];
    const int side = eta > 0.;
    const double rho = zFace / std::sinh(std::abs(eta));
    const int best =
        face_ ? grids[side].nearest(rho * std::cos(phi), rho * std::sin(phi)) : grids[side].nearest(eta, phi);
    if (best < 0)
      continue;
    const int j = pointRegion[side][best];
    auto const &track = *tk;
    regions[j].eTrack +=
        regionalExpectedDeposit(depositMomentum(c), expectedDepositResponse_, expectedDepositLogSlope_);
    const bool jetMember =
        tk.key() < trackMode.size() && trackMode[tk.key()] == static_cast<int>(TrackMode::kJetMember);
    if (vertexValid && jetMember && std::abs(track.dz(vertices.front().position())) < maxDz_)
      pvTrackPt[j] += track.pt();
  }
  std::vector<char> passing(regions.size(), 0);
  for (std::size_t j = 0; j < regions.size(); ++j)
    passing[j] = vertexValid && regions[j].eCalo > 0. && pvTrackPt[j] >= minPVTrackPt_;

  Output out;
  std::vector<std::vector<edm::Ptr<Trackster>>> regionTracksters(regions.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    auto const &c = candidates[i];
    if (c.charge() == 0) {
      std::vector<edm::Ptr<Trackster>> own;
      std::vector<const Trackster *> ownTracksters;
      for (auto const &t : c.tracksters())
        if (t.isNonnull() && t.id() == candidateTracksters_h.id()) {
          own.push_back(t);
          ownTracksters.push_back(t.get());
        }
      const int j = own.empty() ? -1 : regionOfTracksters(ownTracksters, layerClusters, lcRegion);
      if (j >= 0 && passing[j]) {
        regionTracksters[j].insert(regionTracksters[j].end(), own.begin(), own.end());
        continue;
      }
    }
    out.candidates.push_back(c);
    out.source.push_back(static_cast<int>(i));
  }
  for (std::size_t j = 0; j < regions.size(); ++j) {
    if (!passing[j])
      continue;
    const auto p4 = regionalNeutralP4(regions[j]);
    if (!p4)
      continue;
    TICLCandidate neutral(0, *p4);
    neutral.setPdgId(130);
    neutral.setRawEnergy(regions[j].eCalo);
    for (auto const &ts : regionTracksters[j])
      neutral.appendTrackster(ts);
    out.candidates.push_back(neutral);
    out.source.push_back(-1);
  }
  return out;
}

void TICLCandidateRegionalBalanceProducer::produce(edm::StreamID, edm::Event &evt, const edm::EventSetup &es) const {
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
  } else if (jetRegions_) {
    out = regionBalance(evt, es, candidates, evt.getHandle(candidateTracksters_token_));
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
  desc.add<bool>("useCorrectedTrackMomentum", false)
      ->setComment(
          "The expected deposit of a charged pion whose candidate momentum is below its track momentum uses the "
          "candidate momentum (correctUnreliableTracks of the candidate producer).");
  desc.add<double>("expectedDepositLogSlope", 0.0915)
      ->setComment("Log slope of the expected raw deposit (response + logSlope ln p) p of a track.");
  desc.add<edm::InputTag>("regions", edm::InputTag(""))
      ->setComment(
          "Jet regions: a TracksterLinksProducer with the CLUEstering2D linking. Empty: the final tracksters are the "
          "regions.");
  desc.add<std::vector<edm::InputTag>>("regionMembers",
                                       {edm::InputTag("ticlTracksterLinks"), edm::InputTag("ticlTrackstersRecovery")})
      ->setComment("With regions: the tracksters_collections of the region producer.");
  desc.add<std::string>("regionCoordinates", "etaPhi")
      ->setComment("With regions: the coordinates of the region producer, etaPhi or face.");
  desc.add<double>("regionMaxDistance", 0.10)
      ->setComment("With regions: the maxDistance of the region producer; the reach of a track impact.");
  descriptions.add("ticlCandidateRegionalBalanceProducer", desc);
}

DEFINE_FWK_MODULE(TICLCandidateRegionalBalanceProducer);
