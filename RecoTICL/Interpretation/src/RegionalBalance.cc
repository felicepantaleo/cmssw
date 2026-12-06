#include "RecoTICL/Interpretation/interface/RegionalBalance.h"

#include <algorithm>
#include <cmath>

#include "DataFormats/Math/interface/deltaPhi.h"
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

  int regionOfTracksters(const std::vector<const Trackster *> &tracksters,
                         const std::vector<reco::CaloCluster> &layerClusters,
                         const std::vector<int> &lcRegion) {
    std::vector<std::pair<int, double>> w;
    double total = 0.;
    for (auto const *t : tracksters) {
      auto const &v = t->vertices();
      auto const &m = t->vertex_multiplicity();
      for (std::size_t i = 0; i < v.size() && i < m.size(); ++i) {
        if (v[i] >= layerClusters.size() || !(m[i] > 0.f))
          continue;
        const double e = layerClusters[v[i]].energy() / m[i];
        total += e;
        const int j = lcRegion[v[i]];
        if (j < 0)
          continue;
        auto it = std::find_if(w.begin(), w.end(), [j](auto const &x) { return x.first == j; });
        if (it == w.end())
          w.emplace_back(j, e);
        else
          it->second += e;
      }
    }
    auto best = std::max_element(w.begin(), w.end(), [](auto const &a, auto const &b) { return a.second < b.second; });
    return best != w.end() && best->second > 0.5 * total ? best->first : -1;
  }

  NearestPointGrid::NearestPointGrid(const std::vector<float> &x,
                                     const std::vector<float> &y,
                                     const std::vector<char> &use,
                                     double maxDistance,
                                     bool periodicY)
      : x_(x), y_(y), maxDistance_(maxDistance), periodicY_(periodicY) {
    double hiX = -1., loY = 0., hiY = -1.;
    bool any = false;
    for (std::size_t i = 0; i < x.size(); ++i)
      if (use[i]) {
        loX_ = any ? std::min<double>(loX_, x[i]) : x[i];
        hiX = any ? std::max<double>(hiX, x[i]) : x[i];
        loY = any ? std::min<double>(loY, y[i]) : y[i];
        hiY = any ? std::max<double>(hiY, y[i]) : y[i];
        any = true;
      }
    if (!any)
      return;
    nX_ = static_cast<long>(std::floor((hiX - loX_) / maxDistance_)) + 1;
    if (periodicY_) {
      nY_ = std::max(3L, static_cast<long>(std::floor(2. * M_PI / maxDistance_)));
      cellY_ = 2. * M_PI / nY_;
      loY_ = -M_PI;
    } else {
      cellY_ = maxDistance_;
      loY_ = loY;
      nY_ = static_cast<long>(std::floor((hiY - loY) / cellY_)) + 1;
    }
    cells_.assign(nX_ * nY_, {});
    for (std::size_t i = 0; i < x.size(); ++i)
      if (use[i]) {
        const auto [ix, iy] = cellOf(x[i], y[i]);
        cells_[ix * nY_ + iy].push_back(i);
      }
  }

  long NearestPointGrid::wrap(long iy) const { return periodicY_ ? ((iy % nY_) + nY_) % nY_ : iy; }

  std::pair<long, long> NearestPointGrid::cellOf(double x, double y) const {
    if (periodicY_)
      y -= 2. * M_PI * std::floor((y + M_PI) / (2. * M_PI));
    return {static_cast<long>(std::floor((x - loX_) / maxDistance_)),
            wrap(static_cast<long>(std::floor((y - loY_) / cellY_)))};
  }

  int NearestPointGrid::nearest(double x, double y) const {
    if (cells_.empty())
      return -1;
    const auto [ix, iy] = cellOf(x, y);
    int best = -1;
    double bestD2 = maxDistance_ * maxDistance_;
    for (long dx = -1; dx <= 1; ++dx) {
      const long kx = ix + dx;
      if (kx < 0 || kx >= nX_)
        continue;
      for (long dy = -1; dy <= 1; ++dy) {
        const long ky = periodicY_ ? wrap(iy + dy) : iy + dy;
        if (ky < 0 || ky >= nY_)
          continue;
        for (int i : cells_[kx * nY_ + ky]) {
          const double a = x_[i] - x;
          const double b = periodicY_ ? reco::deltaPhi(double(y_[i]), y) : y_[i] - y;
          if (a * a + b * b <= bestD2) {
            bestD2 = a * a + b * b;
            best = i;
          }
        }
      }
    }
    return best;
  }

}  // namespace ticl
