#ifndef RecoTICL_Interpretation_CandidateTracksters_h
#define RecoTICL_Interpretation_CandidateTracksters_h

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <span>
#include <tuple>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/Provenance/interface/ProductID.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"
#include "RecoTICL/Interpretation/interface/ExpectedDeposit.h"
#include "RecoTICL/Interpretation/interface/TrackImpact.h"

namespace ticl {

  // How the layer clusters of a trackster that several candidates hold are given to the candidates.
  struct CandidateTrackstersParameters {
    // true: each layer cluster goes whole to one candidate; false: shared in proportion to the candidate energy.
    bool nearest = true;
    // Track radius [cm] at the HGCAL front and its growth per cm of depth.
    float radius0 = 3.f;
    float radiusSlope = 0.05f;
    // A charged hadron takes layer clusters while its raw energy stays within budgetScale x its expected raw deposit;
    // 0 sets no limit.
    float budgetScale = 0.f;
    ExpectedDeposit deposit{0.67f, 0.04f, 0.2f, 1.5f};
    // Transverse length [cm] at the HGCAL front of an exponential shower profile, which grows as the radius. The track
    // with the smallest distance / length - ln(expected deposit [GeV], at least 0.1) takes a layer cluster first. 0:
    // the nearest track takes it first.
    float profileLength = 0.f;
    // A sub-cluster goes whole to a track that is the nearest one, within its radius, for at least wholeFraction of
    // the energy, when the budget of the track allows it. 0: off.
    float wholeFraction = 0.f;
  };

  // The source tracksters of a candidate, sorted and without repeats: its tracksters of the collection tracksterId
  // and, for a jet-member track, the jet trackster of the track.
  inline std::vector<unsigned int> candidateSourceTracksters(const TICLCandidate &candidate,
                                                             edm::ProductID tracksterId,
                                                             const std::vector<int> &trackToTrackster,
                                                             const std::vector<int> &trackMode) {
    std::vector<unsigned int> sources;
    for (auto const &ptr : candidate.tracksters())
      if (ptr.isNonnull() && ptr.id() == tracksterId)
        sources.push_back(ptr.key());
    auto const track = candidate.trackPtr();
    if (track.isNonnull() && track.key() < trackMode.size() &&
        trackMode[track.key()] == static_cast<int>(TrackMode::kJetMember) && trackToTrackster[track.key()] >= 0)
      sources.push_back(trackToTrackster[track.key()]);
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    return sources;
  }

  // The fraction of each layer cluster that each candidate takes. A candidate holds its source tracksters
  // (candidateSourceTracksters). A layer cluster that one candidate holds goes to it with its fraction in the
  // trackster. A layer cluster that several candidates hold: with nearest, the charged candidates take it nearest
  // track first, within the track radius and their energy budget; the rest goes to the most energetic neutral
  // candidate that holds it, else to no candidate when a budget is set, else to the nearest track. impactOf(c) is the
  // HGCAL impact of the track of candidate c; a track whose impact is not valid takes no contested layer cluster. The
  // budget of candidate c uses correctedMomentum[c] when it is positive, else the track momentum. subClusterOf is the
  // sub-cluster of each layer cluster (-1: none), for wholeFraction.
  template <typename ImpactOf>
  std::vector<std::map<unsigned int, float>> candidateLayerClusterFractions(
      const std::vector<TICLCandidate> &candidates,
      edm::ProductID tracksterId,
      const std::vector<Trackster> &tracksters,
      const std::vector<int> &trackToTrackster,
      const std::vector<int> &trackMode,
      const std::vector<reco::CaloCluster> &layerClusters,
      ImpactOf &&impactOf,
      const CandidateTrackstersParameters &par,
      std::span<const float> correctedMomentum = {},
      std::span<const int> subClusterOf = {}) {
    const unsigned int nC = candidates.size();
    std::vector<std::vector<unsigned int>> holders(tracksters.size());
    std::vector<double> energySum(tracksters.size(), 0.);
    for (unsigned int c = 0; c < nC; ++c) {
      for (auto t : candidateSourceTracksters(candidates[c], tracksterId, trackToTrackster, trackMode)) {
        holders[t].push_back(c);
        energySum[t] += candidates[c].energy();
      }
    }

    std::vector<std::map<unsigned int, float>> fractions(nC);
    std::vector<float> held(nC, 0.f);
    // Contested layer clusters: (trackster, vertex).
    std::vector<std::pair<unsigned int, unsigned int>> contested;
    for (unsigned int t = 0; t < tracksters.size(); ++t) {
      auto const &owners = holders[t];
      if (owners.empty() || energySum[t] <= 0.)
        continue;
      auto const &ts = tracksters[t];
      for (unsigned int k = 0; k < ts.vertices().size(); ++k) {
        const unsigned int lc = ts.vertices()[k];
        const float f = 1.f / ts.vertex_multiplicity()[k];
        if (owners.size() == 1) {
          fractions[owners[0]][lc] += f;
          held[owners[0]] += f * layerClusters[lc].energy();
        } else if (!par.nearest) {
          for (auto c : owners)
            fractions[c][lc] += f * candidates[c].energy() / energySum[t];
        } else {
          contested.emplace_back(t, k);
        }
      }
    }
    if (contested.empty())
      return fractions;

    auto capped = [&](unsigned int c) {
      const int pdg = std::abs(candidates[c].pdgId());
      return par.budgetScale > 0.f && pdg != 11 && pdg != 13;
    };
    auto momentum = [&](unsigned int c) -> float {
      return c < correctedMomentum.size() && correctedMomentum[c] > 0.f ? correctedMomentum[c]
                                                                        : candidates[c].trackPtr()->p();
    };
    // Proposals (key, contested index, candidate) within the track radius, smallest key first; and the nearest track.
    // The key is the distance, or with profileLength distance / length - ln(expected deposit [GeV], at least 0.1).
    std::vector<std::tuple<float, unsigned int, unsigned int>> proposals;
    std::vector<int> nearestTrack(contested.size(), -1);
    for (unsigned int i = 0; i < contested.size(); ++i) {
      auto const &[t, k] = contested[i];
      auto const &cluster = layerClusters[tracksters[t].vertices()[k]];
      float best = std::numeric_limits<float>::infinity();
      for (auto c : holders[t]) {
        if (candidates[c].trackPtr().isNull())
          continue;
        auto const &impact = impactOf(c);
        const float d = impactTransverseDistance(impact, cluster.position());
        if (d < best) {
          best = d;
          nearestTrack[i] = c;
        }
        const float depth = std::max(0.f, std::abs(static_cast<float>(cluster.z())) - std::abs(impact.position.z()));
        const float radius = par.radius0 + par.radiusSlope * depth;
        if (d < radius) {
          float key = d;
          if (par.profileLength > 0.f) {
            constexpr float kMinDeposit = 0.1f;  // [GeV]
            const float logDeposit = std::log(std::max(par.deposit(momentum(c)), kMinDeposit));
            const float length = par.profileLength * radius / par.radius0;
            key = d / length - logDeposit;
          }
          proposals.emplace_back(key, i, c);
        }
      }
    }
    std::sort(proposals.begin(), proposals.end());
    std::vector<bool> assigned(contested.size(), false);
    if (par.wholeFraction > 0.f && !subClusterOf.empty()) {
      // (trackster, sub-cluster): its energy, its contested indices, and the energy nearest to each track.
      struct SubCluster {
        float energy = 0.f;
        std::vector<unsigned int> members;
        std::map<unsigned int, float> nearest;
      };
      std::map<std::pair<unsigned int, int>, SubCluster> subClusters;
      std::vector<bool> withinRadius(contested.size(), false);
      for (auto const &[key, i, c] : proposals)
        if (nearestTrack[i] == static_cast<int>(c))
          withinRadius[i] = true;
      auto energyOf = [&](unsigned int i) {
        auto const &[t, k] = contested[i];
        return static_cast<float>(layerClusters[tracksters[t].vertices()[k]].energy()) /
               tracksters[t].vertex_multiplicity()[k];
      };
      for (unsigned int i = 0; i < contested.size(); ++i) {
        auto const &[t, k] = contested[i];
        const int sub = subClusterOf[tracksters[t].vertices()[k]];
        if (sub < 0)
          continue;
        auto &s = subClusters[{t, sub}];
        s.energy += energyOf(i);
        s.members.push_back(i);
        if (withinRadius[i])
          s.nearest[nearestTrack[i]] += energyOf(i);
      }
      // The most energetic sub-cluster first.
      std::vector<const SubCluster *> order;
      order.reserve(subClusters.size());
      for (auto const &[key, s] : subClusters)
        order.push_back(&s);
      std::stable_sort(order.begin(), order.end(), [](auto const *a, auto const *b) { return a->energy > b->energy; });
      for (auto const *s : order) {
        auto const main = std::max_element(
            s->nearest.begin(), s->nearest.end(), [](auto const &a, auto const &b) { return a.second < b.second; });
        if (main == s->nearest.end() || main->second < par.wholeFraction * s->energy)
          continue;
        const unsigned int c = main->first;
        if (capped(c) && held[c] + s->energy > par.budgetScale * par.deposit(momentum(c)))
          continue;
        for (auto i : s->members) {
          auto const &[t, k] = contested[i];
          fractions[c][tracksters[t].vertices()[k]] += 1.f / tracksters[t].vertex_multiplicity()[k];
          assigned[i] = true;
        }
        held[c] += s->energy;
      }
    }
    for (auto const &[key, i, c] : proposals) {
      if (assigned[i])
        continue;
      auto const &[t, k] = contested[i];
      const unsigned int lc = tracksters[t].vertices()[k];
      const float f = 1.f / tracksters[t].vertex_multiplicity()[k];
      const float e = f * layerClusters[lc].energy();
      if (capped(c) && held[c] + e > par.budgetScale * par.deposit(momentum(c)))
        continue;
      fractions[c][lc] += f;
      held[c] += e;
      assigned[i] = true;
    }
    for (unsigned int i = 0; i < contested.size(); ++i) {
      if (assigned[i])
        continue;
      auto const &[t, k] = contested[i];
      const unsigned int lc = tracksters[t].vertices()[k];
      const float f = 1.f / tracksters[t].vertex_multiplicity()[k];
      int neutral = -1;
      for (auto c : holders[t])
        if (candidates[c].trackPtr().isNull() && (neutral < 0 || candidates[c].energy() > candidates[neutral].energy()))
          neutral = c;
      if (neutral >= 0)
        fractions[neutral][lc] += f;
      else if (par.budgetScale <= 0.f && nearestTrack[i] >= 0)
        fractions[nearestTrack[i]][lc] += f;
    }
    return fractions;
  }

  // One trackster per candidate with layer clusters, from the fractions, and the candidate index of each. A candidate
  // with no layer cluster gets no trackster here and keeps its source tracksters: every candidate holds a track or a
  // trackster.
  inline std::vector<Trackster> tracksterOfFractions(const std::vector<std::map<unsigned int, float>> &fractions,
                                                     std::vector<int> &candidateIndex) {
    std::vector<Trackster> result;
    candidateIndex.clear();
    for (unsigned int c = 0; c < fractions.size(); ++c) {
      Trackster merged;
      for (auto const &[lc, f] : fractions[c])
        if (f > 0.f) {
          merged.vertices().push_back(lc);
          merged.vertex_multiplicity().push_back(1.f / f);
        }
      if (merged.vertices().empty())
        continue;
      result.push_back(std::move(merged));
      candidateIndex.push_back(c);
    }
    return result;
  }

  // Gives merged, with its raw energy set, the properties of its source tracksters: the PID probabilities weighted by
  // the source raw energies, the sum of the source regressed energies scaled by raw_energy(merged) over the sum of the
  // source raw energies, and the track and GSF track indices of the sources in order, without repeats. A source
  // without raw energy adds nothing. The regressed energy of merged is not the energy of the candidate that holds it.
  inline void copySourceProperties(Trackster &merged, const std::vector<const Trackster *> &sources) {
    double rawSum = 0.;
    double regressedSum = 0.;
    std::array<double, 8> probabilities{};
    for (auto const *source : sources) {
      if (!(source->raw_energy() > 0.f))
        continue;
      rawSum += source->raw_energy();
      regressedSum += source->regressed_energy();
      for (unsigned int i = 0; i < probabilities.size(); ++i)
        probabilities[i] += source->raw_energy() * source->id_probabilities(i);
      for (int idx : source->trackIdxs())
        if (std::find(merged.trackIdxs().begin(), merged.trackIdxs().end(), idx) == merged.trackIdxs().end())
          merged.addTrackIdx(idx);
      for (int idx : source->gsftrackIdxs())
        if (std::find(merged.gsftrackIdxs().begin(), merged.gsftrackIdxs().end(), idx) == merged.gsftrackIdxs().end())
          merged.addGSFTrackIdx(idx);
    }
    if (!(rawSum > 0.))
      return;
    merged.setRegressedEnergy(static_cast<float>(regressedSum * merged.raw_energy() / rawSum));
    std::array<float, 8> p;
    for (unsigned int i = 0; i < p.size(); ++i)
      p[i] = static_cast<float>(probabilities[i] / rawSum);
    merged.setProbabilities(p.data());
  }

}  // namespace ticl

#endif
