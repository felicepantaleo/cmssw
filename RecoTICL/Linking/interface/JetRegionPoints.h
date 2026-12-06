#ifndef RecoTICL_Linking_JetRegionPoints_h
#define RecoTICL_Linking_JetRegionPoints_h

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "DataFormats/Common/interface/MultiSpan.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"

namespace ticl {

  // The points of the jet regions per endcap side (0: z < 0, 1: z > 0), in input order: every trackster of the first
  // collection, and each trackster of a later collection that shares no layer cluster with a trackster of an earlier
  // collection. A point needs a positive raw energy and a barycenter off the beam axis. Coordinates: (eta, phi) with
  // phi in [0, 2 pi), or with face (x, y) [cm] of the barycenter projected along the line from the origin to the plane
  // |z| = zFace. Weight: the raw energy. index holds the index of each point in the concatenated input.
  struct JetRegionPoints {
    std::array<std::vector<unsigned int>, 2> index;
    std::array<std::vector<float>, 2> c1;
    std::array<std::vector<float>, 2> c2;
    std::array<std::vector<float>, 2> weight;
  };

  inline JetRegionPoints jetRegionPoints(const edm::MultiSpan<Trackster> &tracksters,
                                         std::size_t nLayerClusters,
                                         bool face,
                                         double zFace) {
    JetRegionPoints p;
    std::vector<char> inEarlier(nLayerClusters, 0);
    std::vector<unsigned int> current;
    std::size_t span = 0;
    auto markCurrent = [&]() {
      for (auto i : current)
        for (auto lc : tracksters[i].vertices())
          if (lc < nLayerClusters)
            inEarlier[lc] = 1;
      current.clear();
    };
    for (std::size_t i = 0; i < tracksters.size(); ++i) {
      const auto s = tracksters.spanAndLocalIndex(i).first;
      if (s != span) {
        markCurrent();
        span = s;
      }
      current.push_back(i);
      auto const &t = tracksters[i];
      auto const &v = t.vertices();
      if (s > 0 && std::any_of(v.begin(), v.end(), [&](auto lc) { return lc < nLayerClusters && inEarlier[lc]; }))
        continue;
      auto const &b = t.barycenter();
      if (!(t.raw_energy() > 0.f) || b.z() == 0.f || !(std::hypot(b.x(), b.y()) > 0.))
        continue;
      const int side = b.z() > 0.f;
      double c1, c2;
      if (face) {
        const double f = zFace / std::abs(b.z());
        c1 = b.x() * f;
        c2 = b.y() * f;
      } else {
        const double phi = std::atan2(b.y(), b.x());
        c1 = std::asinh(b.z() / std::hypot(b.x(), b.y()));
        c2 = phi < 0. ? phi + 2. * M_PI : phi;
      }
      p.index[side].push_back(i);
      p.c1[side].push_back(c1);
      p.c2[side].push_back(c2);
      p.weight[side].push_back(t.raw_energy());
    }
    return p;
  }

}  // namespace ticl

#endif
