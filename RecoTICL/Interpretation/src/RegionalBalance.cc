#include "RecoTICL/Interpretation/interface/RegionalBalance.h"

#include <algorithm>
#include <cmath>

#include "DataFormats/Math/interface/deltaR.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"

namespace ticl {

  double regionalExpectedDeposit(double p, double response, double logSlope) {
    return (response + logSlope * std::log(p)) * p;
  }

  std::vector<int> referenceTrackModes(std::size_t nFinals,
                                       const std::vector<int> &trackToTrackster,
                                       const std::vector<int> &trackMode,
                                       const std::vector<int> &neutralIdx) {
    std::vector<int> refMode(nFinals, -9);
    for (std::size_t k = 0; k < trackToTrackster.size(); ++k) {
      const int i = trackToTrackster[k];
      if (i >= 0 && static_cast<std::size_t>(i) < nFinals && refMode[i] == -9)
        refMode[i] = k < trackMode.size() ? trackMode[k] : -1;
    }
    for (int i : neutralIdx)
      if (i >= 0 && static_cast<std::size_t>(i) < nFinals && refMode[i] == -9)
        refMode[i] = 0;
    return refMode;
  }

  void addLayerClusterFractions(const Trackster &trackster, std::vector<float> &sums) {
    auto const &v = trackster.vertices();
    auto const &m = trackster.vertex_multiplicity();
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (v[i] >= sums.size() || i >= m.size() || !(m[i] > 0.f))
        throw cms::Exception("LogicError") << "addLayerClusterFractions: layer cluster " << v[i] << " of "
                                           << sums.size() << " without a valid multiplicity";
      sums[v[i]] += 1.f / m[i];
    }
  }

  std::vector<double> droppedEnergies(const std::vector<Trackster> &finals,
                                      const std::vector<reco::CaloCluster> &layerClusters,
                                      const std::vector<float> &candidateSums) {
    std::vector<float> inFinal(layerClusters.size(), 0.f);
    std::vector<char> held(finals.size(), 0);
    for (std::size_t t = 0; t < finals.size(); ++t) {
      auto const &v = finals[t].vertices();
      auto const &m = finals[t].vertex_multiplicity();
      for (std::size_t i = 0; i < v.size() && i < m.size(); ++i)
        if (v[i] < layerClusters.size() && m[i] > 0.f) {
          inFinal[v[i]] += 1.f / m[i];
          held[t] |= candidateSums[v[i]] > 0.f;
        }
    }
    std::vector<double> dropped(finals.size(), 0.);
    for (std::size_t t = 0; t < finals.size(); ++t) {
      if (!held[t])
        continue;
      auto const &v = finals[t].vertices();
      auto const &m = finals[t].vertex_multiplicity();
      for (std::size_t i = 0; i < v.size() && i < m.size(); ++i)
        if (v[i] < layerClusters.size() && m[i] > 0.f) {
          const float f = inFinal[v[i]];
          dropped[t] += layerClusters[v[i]].energy() * std::max(0.f, std::min(1.f, f) - candidateSums[v[i]]) / m[i] / f;
        }
    }
    return dropped;
  }

  std::vector<char> passingRegions(const std::vector<int> &referenceModes,
                                   const std::vector<double> &pvTrackPt,
                                   double minPVTrackPt,
                                   bool vertexValid) {
    std::vector<char> passing(referenceModes.size(), 0);
    for (std::size_t t = 0; t < referenceModes.size(); ++t)
      passing[t] =
          vertexValid && referenceModes[t] == static_cast<int>(TrackMode::kJetMember) && pvTrackPt[t] >= minPVTrackPt;
    return passing;
  }

  int nearestPassingRegion(
      const std::vector<Trackster> &finals, const std::vector<char> &passing, double eta, double phi, double maxDR) {
    int best = -1;
    double bestDR2 = maxDR * maxDR;
    for (std::size_t t = 0; t < finals.size(); ++t) {
      if (!passing[t])
        continue;
      auto const &b = finals[t].barycenter();
      const double dr2 = reco::deltaR2(eta, phi, b.eta(), b.phi());
      if (dr2 < bestDR2) {
        bestDR2 = dr2;
        best = static_cast<int>(t);
      }
    }
    return best;
  }

  void RegionEnergy::addCalo(double e, double px, double py, double pz) {
    eCalo += e;
    x += e * px;
    y += e * py;
    z += e * pz;
  }

  void RegionEnergy::addCalo(const Trackster &trackster) {
    auto const &b = trackster.barycenter();
    addCalo(trackster.raw_energy(), b.x(), b.y(), b.z());
  }

  TICLCandidate::LorentzVector masslessAlong(double e, double x, double y, double z) {
    const double r = std::sqrt(x * x + y * y + z * z);
    return r > 0. ? TICLCandidate::LorentzVector(e * x / r, e * y / r, e * z / r, e) : TICLCandidate::LorentzVector();
  }

  std::optional<TICLCandidate::LorentzVector> regionalNeutralP4(const RegionEnergy &region) {
    const double e = std::max(0., region.eCalo - region.eTrack);
    if (!(e > 0.) || !(region.eCalo > 0.))
      return std::nullopt;
    return masslessAlong(e, region.x / region.eCalo, region.y / region.eCalo, region.z / region.eCalo);
  }

}  // namespace ticl
