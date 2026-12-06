#ifndef RecoTICL_Interpretation_RegionalBalance_h
#define RecoTICL_Interpretation_RegionalBalance_h

#include <cstddef>
#include <optional>
#include <vector>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"

namespace ticl {

  // Expected raw HGCAL deposit (response + logSlope ln p) p of a charged hadron of momentum p.
  double regionalExpectedDeposit(double p, double response, double logSlope);

  // Reference mode of each final trackster: the track mode of the first track, in trackToTrackster order, that points
  // to it; else 0 when it is in neutralIdx; else -9.
  std::vector<int> referenceTrackModes(std::size_t nFinals,
                                       const std::vector<int> &trackToTrackster,
                                       const std::vector<int> &trackMode,
                                       const std::vector<int> &neutralIdx);

  // Adds 1 / multiplicity of each layer cluster of the trackster to sums, which has one entry per layer cluster.
  // Throws for a layer cluster outside sums and for a missing or non-positive multiplicity.
  void addLayerClusterFractions(const Trackster &trackster, std::vector<float> &sums);

  // Dropped energy of each final trackster: sum over its layer clusters of E max(0, min(1, F) - A) / m / F, with F the
  // sum of 1 / m over the final tracksters and A the sum over the candidate tracksters (candidateSums). Only a final
  // trackster with at least one layer cluster with A > 0 has dropped energy.
  std::vector<double> droppedEnergies(const std::vector<Trackster> &finals,
                                      const std::vector<reco::CaloCluster> &layerClusters,
                                      const std::vector<float> &candidateSums);

  // A final trackster passes the gate when the vertex is valid, its reference mode is the jet member mode and the pT
  // sum of its jet-member tracks from the vertex (pvTrackPt) is at least minPVTrackPt.
  std::vector<char> passingRegions(const std::vector<int> &referenceModes,
                                   const std::vector<double> &pvTrackPt,
                                   double minPVTrackPt,
                                   bool vertexValid);

  // Index of the passing final trackster whose barycenter is nearest to (eta, phi) with dR < maxDR, else -1.
  int nearestPassingRegion(
      const std::vector<Trackster> &finals, const std::vector<char> &passing, double eta, double phi, double maxDR);

  // Calorimeter energy, expected track deposit and raw-energy-weighted position of a region.
  struct RegionEnergy {
    double eCalo = 0.;
    double eTrack = 0.;
    double x = 0.;
    double y = 0.;
    double z = 0.;
    void addCalo(double e, double px, double py, double pz);
    // The raw energy of the trackster at its barycenter.
    void addCalo(const Trackster &trackster);
  };

  // Massless four-vector of energy e along (x, y, z) seen from the origin; zero at the origin.
  TICLCandidate::LorentzVector masslessAlong(double e, double x, double y, double z);

  // Four-vector of the neutral of a region: energy max(0, eCalo - eTrack) along the raw-energy-weighted position. No
  // value when this energy or eCalo is not positive.
  std::optional<TICLCandidate::LorentzVector> regionalNeutralP4(const RegionEnergy &region);

}  // namespace ticl

#endif
