#include "RecoTICL/Interpretation/plugins/JetInterpretationAlgo.h"
#include "RecoTICL/Interpretation/interface/JetVariants.h"

#include <algorithm>
#include <cmath>

#include "DataFormats/Math/interface/deltaR.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/Exception.h"

using namespace ticl;

JetInterpretationAlgo::JetInterpretationAlgo(const edm::ParameterSet &conf, edm::ConsumesCollector iC)
    : TICLInterpretationAlgoBase(conf, iC),
      delta_tk_ts_(conf.getParameter<float>("delta_tk_ts")),
      min_trackster_energy_(conf.getParameter<float>("min_trackster_energy")),
      min_jet_energy_over_p_(conf.getParameter<float>("min_jet_energy_over_p")),
      min_jet_min_sum_p_(conf.getParameter<float>("min_jet_energy_over_p_min_sum_p")),
      recovery_max_distance_(conf.getParameter<float>("recovery_max_distance")),
      expectedDeposit_{conf.getParameter<float>("expectedDepositResponse"),
                       conf.getParameter<float>("expectedDepositLogSlope"),
                       conf.getParameter<float>("recoveryMinDepositFraction"),
                       conf.getParameter<float>("recoveryMaxDepositFraction")} {}

JetInterpretationAlgo::~JetInterpretationAlgo() {}

void JetInterpretationAlgo::initialize(const HGCalDDDConstants * /*hgcons*/,
                                       const ticlgeom::Tools /*rhtools*/,
                                       const edm::ESHandle<MagneticField> /*bfieldH*/,
                                       const edm::ESHandle<Propagator> /*propH*/) {}

float JetInterpretationAlgo::trackDistance(const Inputs &input,
                                           const reco::Track &tk,
                                           size_t iTrack,
                                           const Vector &point) const {
  return trackTransverseDistance((*input.impacts)[iTrack], tk, point);
}

bool JetInterpretationAlgo::inTrackWindow(size_t iTrack, unsigned iTs) const {
  // deltaR is at least |deta| up to float rounding, so the |deta| test with a margin rejects no window pair.
  constexpr float kEtaMargin = 1.001f;
  const auto &w = windows_[iTrack];
  const auto &t = tracksterAxes_[iTs];
  return t.z * w.z > 0.f && std::abs(t.eta - w.eta) < kEtaMargin * delta_tk_ts_ &&
         reco::deltaR(t.eta, t.phi, w.eta, w.phi) < delta_tk_ts_;
}

void JetInterpretationAlgo::fillWindows(std::size_t nTracks) {
  // Candidates from the tracksters sorted in eta, in a range wider than the eta test of inTrackWindow; inTrackWindow
  // selects among them.
  constexpr float kSearchMargin = 1.01f;
  std::vector<std::pair<float, unsigned>> byEta;
  byEta.reserve(tracksterAxes_.size());
  for (unsigned iTs = 0; iTs < tracksterAxes_.size(); ++iTs)
    if (std::isfinite(tracksterAxes_[iTs].eta))
      byEta.emplace_back(tracksterAxes_[iTs].eta, iTs);
  std::sort(byEta.begin(), byEta.end());
  windowStart_.assign(nTracks + 1, 0);
  windowTracksters_.clear();
  for (const unsigned iTrack : selectedTracks_) {
    windowStart_[iTrack] = static_cast<unsigned>(windowTracksters_.size());
    const float eta = windows_[iTrack].eta;
    const float half = kSearchMargin * delta_tk_ts_;
    auto it =
        std::lower_bound(byEta.begin(), byEta.end(), eta - half, [](auto const &a, float v) { return a.first < v; });
    const auto first = windowTracksters_.size();
    for (; it != byEta.end() && !(eta + half < it->first); ++it)
      if (inTrackWindow(iTrack, it->second))
        windowTracksters_.push_back(it->second);
    std::sort(windowTracksters_.begin() + first, windowTracksters_.end());
    windowStart_[iTrack + 1] = static_cast<unsigned>(windowTracksters_.size());
  }
  // A track that is not selected has an empty window.
  for (std::size_t iTrack = 1; iTrack <= nTracks; ++iTrack)
    windowStart_[iTrack] = std::max(windowStart_[iTrack], windowStart_[iTrack - 1]);
  tracksterTrackStart_.assign(tracksterAxes_.size() + 1, 0);
  for (const unsigned iTs : windowTracksters_)
    ++tracksterTrackStart_[iTs + 1];
  for (std::size_t iTs = 1; iTs < tracksterTrackStart_.size(); ++iTs)
    tracksterTrackStart_[iTs] += tracksterTrackStart_[iTs - 1];
  tracksterTracks_.resize(windowTracksters_.size());
  std::vector<unsigned> next(tracksterTrackStart_.begin(), tracksterTrackStart_.end() - 1);
  for (const unsigned iTrack : selectedTracks_)
    for (unsigned k = windowStart_[iTrack]; k < windowStart_[iTrack + 1]; ++k)
      tracksterTracks_[next[windowTracksters_[k]]++] = iTrack;
}

void JetInterpretationAlgo::fillEventCache(const Inputs &input) {
  const auto &tracks = *input.tracksHandle;
  const auto &maskTracks = input.maskedTracks;
  const auto &tracksters = input.tracksters;
  if (input.impacts == nullptr)
    throw cms::Exception("Configuration") << "JetInterpretationAlgo: the track impacts are required";
  selectedTracks_.clear();
  for (unsigned iTrack = 0; iTrack < tracks.size(); ++iTrack)
    if (maskTracks[iTrack])
      selectedTracks_.push_back(iTrack);
  windows_.assign(tracks.size(), TrackWindow());
  for (const unsigned iTrack : selectedTracks_) {
    const auto &tk = tracks[iTrack];
    auto &w = windows_[iTrack];
    if ((*input.impacts)[iTrack].valid) {
      const auto &pos = (*input.impacts)[iTrack].position;
      w = {pos.eta(), pos.barePhi(), pos.z()};
    } else {
      const auto dir = tk.outerOk() ? tk.outerMomentum() : tk.momentum();
      w = {static_cast<float>(dir.eta()), static_cast<float>(dir.phi()), static_cast<float>(dir.z())};
    }
  }
  tracksterAxes_.resize(tracksters.size());
  for (unsigned iTs = 0; iTs < tracksters.size(); ++iTs) {
    const auto &bary = tracksters[iTs].barycenter();
    tracksterAxes_[iTs] = {bary.eta(), bary.phi(), bary.z()};
  }
  fillWindows(tracks.size());
  footprints_.assign(tracks.size(), {});
  footprintEnergies_.assign(tracks.size(), 0.f);
  for (const unsigned iTrack : selectedTracks_)
    footprints_[iTrack] = footprint(input, iTrack, footprintEnergies_[iTrack]);
}

void JetInterpretationAlgo::makeOpinions(const Inputs &input,
                                         edm::Handle<MtdHostCollection> /*inputTiming_h*/,
                                         std::vector<Trackster> &hypothesisTracksters,
                                         std::vector<Hypothesis> &hypotheses) {
  const auto &tracks = *input.tracksHandle;
  const auto &tracksters = input.tracksters;
  fillEventCache(input);

  // One jet per trackster with at least two tracks in its window, scored by the balance of E and the summed p.
  for (unsigned iTs = 0; iTs < tracksters.size(); ++iTs) {
    const auto &ts = tracksters[iTs];
    if (ts.raw_energy() < min_trackster_energy_)
      continue;
    std::vector<int> inTracks;
    float sumP = 0.f;
    for (unsigned k = tracksterTrackStart_[iTs]; k < tracksterTrackStart_[iTs + 1]; ++k) {
      const unsigned iTrack = tracksterTracks_[k];
      inTracks.push_back(static_cast<int>(iTrack));
      sumP += tracks[iTrack].p();
    }
    if (inTracks.size() < 2)
      continue;
    const float e = ts.raw_energy();
    if (jetEnergyTooLow(e, sumP, min_jet_energy_over_p_, min_jet_min_sum_p_))
      continue;
    const float balance = 1.f - std::abs(e - sumP) / std::max(e, sumP);
    if (balance <= 0.f)
      continue;
    Hypothesis h;
    h.type = Hypothesis::Type::Jet;
    h.score = balance;
    h.trackIdxs = std::move(inTracks);
    h.tracksterIdx = static_cast<int>(hypothesisTracksters.size());
    hypothesisTracksters.push_back(ts);
    hypotheses.push_back(std::move(h));
  }

  makeSharedFootprintOpinions(input, hypothesisTracksters, hypotheses);
  if (input.jetRegions != nullptr)
    makeRegionOpinions(input, hypothesisTracksters, hypotheses);
  makeRecoveryOpinions(input, hypothesisTracksters, hypotheses);
}

void JetInterpretationAlgo::makeRegionOpinions(const Inputs &input,
                                               std::vector<Trackster> &hypothesisTracksters,
                                               std::vector<Hypothesis> &hypotheses) const {
  const auto &tracks = *input.tracksHandle;
  const auto &tracksters = input.tracksters;
  const auto &regions = *input.jetRegions;
  std::vector<int> memberRegion(tracksters.size(), -1);
  for (std::size_t r = 0; r < regions.size(); ++r)
    for (auto iTs : regions[r]) {
      if (iTs >= tracksters.size())
        throw cms::Exception("LogicError")
            << "JetInterpretationAlgo: jet region member " << iTs << " of " << tracksters.size() << " tracksters";
      if (memberRegion[iTs] < 0)
        memberRegion[iTs] = static_cast<int>(r);
    }
  std::vector<int> trackRegion(tracks.size(), -1);
  std::vector<float> trackP(tracks.size(), 0.f);
  for (const unsigned iTrack : selectedTracks_) {
    trackP[iTrack] = tracks[iTrack].p();
    float best = delta_tk_ts_;
    for (unsigned k = windowStart_[iTrack]; k < windowStart_[iTrack + 1]; ++k) {
      const unsigned iTs = windowTracksters_[k];
      if (memberRegion[iTs] < 0)
        continue;
      const auto &w = windows_[iTrack];
      const auto &t = tracksterAxes_[iTs];
      const float dR = reco::deltaR(t.eta, t.phi, w.eta, w.phi);
      if (dR < best) {
        best = dR;
        trackRegion[iTrack] = memberRegion[iTs];
      }
    }
  }
  std::vector<float> energy(tracksters.size());
  for (unsigned iTs = 0; iTs < tracksters.size(); ++iTs)
    energy[iTs] = tracksters[iTs].raw_energy();
  for (auto &jet : regionJets(regions, trackRegion, trackP, energy, min_jet_energy_over_p_, min_jet_min_sum_p_)) {
    Trackster merged;
    merged.mergeTracksters(tracksters, jet.tracksters);
    Hypothesis h;
    h.type = Hypothesis::Type::Jet;
    h.score = jet.score;
    h.trackIdxs = std::move(jet.tracks);
    h.tracksterIdx = static_cast<int>(hypothesisTracksters.size());
    hypothesisTracksters.push_back(std::move(merged));
    hypotheses.push_back(std::move(h));
  }
}

void JetInterpretationAlgo::makeRecoveryOpinions(const Inputs &input,
                                                 std::vector<Trackster> &hypothesisTracksters,
                                                 std::vector<Hypothesis> &hypotheses) const {
  // A track with a footprint raw energy in [recoveryMinDepositFraction, recoveryMaxDepositFraction] times its
  // expected deposit gives a charged hadron on that footprint.
  const auto &tracks = *input.tracksHandle;
  const auto &tracksters = input.tracksters;
  for (const unsigned iTrack : selectedTracks_) {
    const auto &nearby = footprints_[iTrack];
    if (nearby.empty())
      continue;
    const float p = tracks[iTrack].p();
    if (p <= 0.f)
      continue;
    const float deposit = expectedDeposit_(p);
    const float sumE = footprintEnergies_[iTrack];
    if (!expectedDeposit_.inRecoveryBand(sumE, deposit))
      continue;
    Hypothesis h;
    h.type = Hypothesis::Type::RecoveryChargedHadron;
    h.score = ExpectedDeposit::score(sumE, deposit);
    h.trackIdx = static_cast<int>(iTrack);
    Trackster merged;
    for (unsigned iTs : nearby)
      merged.mergeTracksters(tracksters[iTs]);
    h.tracksterIdx = static_cast<int>(hypothesisTracksters.size());
    hypothesisTracksters.push_back(std::move(merged));
    hypotheses.push_back(std::move(h));
  }
}

std::vector<unsigned> JetInterpretationAlgo::footprint(const Inputs &input, size_t iTrack, float &sumE) const {
  const auto &tk = (*input.tracksHandle)[iTrack];
  const auto &tracksters = input.tracksters;
  const float deposit = expectedDeposit_(tk.p());
  std::vector<unsigned> nearby;
  sumE = 0.f;
  // Nearest first. Skip a trackster that takes the sum above recoveryMaxDepositFraction times the expected deposit. Stop
  // at the expected deposit.
  std::vector<std::pair<float, unsigned>> byDistance;
  for (unsigned k = windowStart_[iTrack]; k < windowStart_[iTrack + 1]; ++k) {
    const unsigned iTs = windowTracksters_[k];
    const float dist = trackDistance(input, tk, iTrack, tracksters[iTs].barycenter());
    if (dist < recovery_max_distance_)
      byDistance.emplace_back(dist, iTs);
  }
  std::sort(byDistance.begin(), byDistance.end());
  for (auto const &[dist, iTs] : byDistance) {
    if (sumE >= deposit)
      break;
    const float e = tracksters[iTs].raw_energy();
    if (sumE + e > expectedDeposit_.maxFraction * deposit)
      continue;
    nearby.push_back(iTs);
    sumE += e;
  }
  return nearby;
}

void JetInterpretationAlgo::makeSharedFootprintOpinions(const Inputs &input,
                                                        std::vector<Trackster> &hypothesisTracksters,
                                                        std::vector<Hypothesis> &hypotheses) const {
  // Tracks whose footprints share a trackster form one group. A group with at least two tracks gives one Jet
  // hypothesis with all its tracks and the union of their footprints.
  const auto &tracks = *input.tracksHandle;
  const auto &tracksters = input.tracksters;

  std::vector<int> parent(tracks.size());
  for (size_t i = 0; i < parent.size(); ++i)
    parent[i] = static_cast<int>(i);
  auto find = [&parent](int i) {
    while (parent[i] != i)
      i = parent[i] = parent[parent[i]];
    return i;
  };
  std::vector<int> ownerOf(tracksters.size(), -1);
  for (size_t iTrack = 0; iTrack < tracks.size(); ++iTrack) {
    for (unsigned iTs : footprints_[iTrack]) {
      if (ownerOf[iTs] < 0)
        ownerOf[iTs] = static_cast<int>(iTrack);
      else
        parent[find(static_cast<int>(iTrack))] = find(ownerOf[iTs]);
    }
  }

  std::vector<std::vector<int>> groupTracks(tracks.size());
  for (size_t iTrack = 0; iTrack < tracks.size(); ++iTrack)
    if (!footprints_[iTrack].empty())
      groupTracks[find(static_cast<int>(iTrack))].push_back(static_cast<int>(iTrack));
  std::vector<bool> inGroup(tracksters.size(), false);
  for (auto const &members : groupTracks) {
    if (members.size() < 2)
      continue;
    float sumP = 0.f;
    for (int iTk : members)
      sumP += tracks[iTk].p();
    std::vector<unsigned> groupTracksters;
    for (int iTk : members)
      for (unsigned iTs : footprints_[iTk])
        if (!inGroup[iTs]) {
          inGroup[iTs] = true;
          groupTracksters.push_back(iTs);
        }
    Trackster merged;
    float e = 0.f;
    for (unsigned iTs : groupTracksters) {
      merged.mergeTracksters(tracksters[iTs]);
      e += tracksters[iTs].raw_energy();
      inGroup[iTs] = false;
    }
    if (jetEnergyTooLow(e, sumP, min_jet_energy_over_p_, min_jet_min_sum_p_))
      continue;
    const float balance = 1.f - std::abs(e - sumP) / std::max(e, sumP);
    if (balance <= 0.f)
      continue;
    Hypothesis h;
    h.type = Hypothesis::Type::Jet;
    h.score = balance;
    h.trackIdxs = members;
    h.tracksterIdx = static_cast<int>(hypothesisTracksters.size());
    hypothesisTracksters.push_back(std::move(merged));
    hypotheses.push_back(std::move(h));
  }
}

void JetInterpretationAlgo::fillPSetDescription(edm::ParameterSetDescription &desc) {
  desc.add<float>("delta_tk_ts", 0.1f)->setComment("(eta,phi) window to associate tracks to a trackster.");
  desc.add<float>("min_trackster_energy", 5.0f)
      ->setComment("Min trackster raw energy [GeV] for a jet (multi-track) reading.");
  desc.add<float>("min_jet_energy_over_p", 0.f)
      ->setComment("Min ratio of the raw energy of a jet footprint to the summed momentum of its tracks.");
  desc.add<float>("min_jet_energy_over_p_min_sum_p", 0.f)
      ->setComment("Min summed momentum [GeV] of the tracks of a jet for the min_jet_energy_over_p test.");
  desc.add<float>("recovery_max_distance", 5.f)
      ->setComment(
          "Recovery footprint: the tracksters in the window within this transverse distance [cm] of the track, nearest "
          "first, up to the expected deposit.");
  // TICLInterpretationProducer adds expectedDepositResponse, expectedDepositLogSlope, recoveryMinDepositFraction and
  // recoveryMaxDepositFraction from its own parameters.
  TICLInterpretationAlgoBase::fillPSetDescription(desc);
}
