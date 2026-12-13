#include "RecoTICL/Inference/interface/TracksterPFNImage.h"
#include "RecoTICL/Common/interface/LayerClusterHit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace ticl {

  TracksterPFNImage::TracksterPFNImage(const std::vector<reco::CaloCluster>& layerClusters,
                                       const ticlgeom::Tools& tools,
                                       int nLayers,
                                       int nClusters)
      : layerClusters_(layerClusters),
        tools_(tools),
        nLayers_(nLayers),
        nClusters_(nClusters),
        clusterFeatures_(layerClusters.size()),
        seenClusters_(nLayers) {}

  void TracksterPFNImage::fill(const Trackster& ts, std::span<float> image) {
    const int vtxCount = static_cast<int>(ts.vertices().size());
    byEnergy_.clear();
    for (int k = 0; k < vtxCount; ++k)
      byEnergy_.emplace_back(layerClusters_[ts.vertices(k)].energy(), k);
    std::sort(byEnergy_.begin(), byEnergy_.end(), [](auto const& a, auto const& b) { return a.first > b.first; });

    std::fill(seenClusters_.begin(), seenClusters_.end(), 0);

    for (auto const& [clusterEnergy, k] : byEnergy_) {
      const unsigned int v = ts.vertices(k);
      auto const& cl = layerClusters_[v];
      auto& features = clusterFeatures_[v];
      if (features.layer == ClusterFeatures::kNotComputed)
        features.layer = tools_.getLayerWithOffset(layerClusterHit(cl)) - 1;

      const int j = features.layer;
      if (j < 0 || j >= nLayers_)
        continue;
      if (seenClusters_[j] >= nClusters_)
        continue;
      if (!features.hasAngles) {
        features.absEta = static_cast<float>(std::abs(cl.eta()));
        features.phi = static_cast<float>(cl.phi());
        features.hasAngles = true;
      }

      const std::size_t base = static_cast<std::size_t>(j) * (nClusters_ * kFeatures) +
                               static_cast<std::size_t>(seenClusters_[j]) * kFeatures;
      image[base + 0] = static_cast<float>(clusterEnergy / static_cast<float>(ts.vertex_multiplicity(k)));
      image[base + 1] = features.absEta;
      image[base + 2] = features.phi;
      image[base + 3] = static_cast<float>(cl.x());
      image[base + 4] = static_cast<float>(cl.y());
      image[base + 5] = static_cast<float>(std::abs(cl.z()));
      image[base + 6] = static_cast<float>(cl.hitsAndFractions().size());

      ++seenClusters_[j];
    }
  }

}  // namespace ticl
