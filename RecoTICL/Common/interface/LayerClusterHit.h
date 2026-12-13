#ifndef RecoTICL_Common_LayerClusterHit_h
#define RecoTICL_Common_LayerClusterHit_h

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/DetId/interface/DetId.h"

namespace ticl {
  // The hit that gives the detector, the side and the layer of a layer cluster: its seed when the seed is an HGCAL cell
  // (all the hits of an HGCAL layer cluster share them), else its first hit.
  inline DetId layerClusterHit(const reco::CaloCluster &layerCluster) {
    const DetId seed = layerCluster.seed();
    const auto det = seed.det();
    if (det == DetId::HGCalEE || det == DetId::HGCalHSi || det == DetId::HGCalHSc)
      return seed;
    return layerCluster.hitsAndFractions()[0].first;
  }
}  // namespace ticl

#endif
