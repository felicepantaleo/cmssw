#ifndef RecoTICL_Inference_TracksterPFNImage_h
#define RecoTICL_Inference_TracksterPFNImage_h

#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/TICLGeomTools.h"

namespace ticl {

  // The layer-cluster image of the PFN models: per layer, the layer clusters of the trackster in descending energy, with
  // the features energy / multiplicity, |eta|, phi, x, y, |z| and the number of hits. One filler serves the tracksters
  // of one event: it keeps the layer and the angles of each layer cluster.
  class TracksterPFNImage {
  public:
    static constexpr int kFeatures = 7;

    TracksterPFNImage(const std::vector<reco::CaloCluster>& layerClusters,
                      const ticlgeom::Tools& tools,
                      int nLayers,
                      int nClusters);

    int size() const { return nLayers_ * nClusters_ * kFeatures; }

    // Writes the image of ts into image, which holds size() zeros.
    void fill(const Trackster& ts, std::span<float> image);

  private:
    struct ClusterFeatures {
      static constexpr int kNotComputed = std::numeric_limits<int>::min();
      int layer = kNotComputed;
      bool hasAngles = false;
      float absEta = 0.f;
      float phi = 0.f;
    };

    const std::vector<reco::CaloCluster>& layerClusters_;
    const ticlgeom::Tools& tools_;
    const int nLayers_;
    const int nClusters_;
    std::vector<ClusterFeatures> clusterFeatures_;
    std::vector<int> seenClusters_;
    // (energy, index in the trackster) of the layer clusters of one trackster, in descending energy
    std::vector<std::pair<double, int>> byEnergy_;
  };

}  // namespace ticl

#endif
