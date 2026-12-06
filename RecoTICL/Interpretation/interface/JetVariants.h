#ifndef RecoTICL_Interpretation_JetVariants_h
#define RecoTICL_Interpretation_JetVariants_h

#include <cstddef>
#include <span>
#include <vector>

#include "RecoTICL/Interpretation/interface/ExpectedDeposit.h"

namespace ticl {

  // The tracks of a Jet hypothesis and its footprint (layer clusters and their multiplicities).
  struct JetFootprint {
    std::vector<int> tracks;
    std::vector<unsigned int> vertices;
    std::vector<float> multiplicities;
  };

  // True when a jet fails the energy test: its summed track momentum sumP is at least minSumP and its raw energy is
  // below minEnergyOverP x sumP.
  inline bool jetEnergyTooLow(float energy, float sumP, float minEnergyOverP, float minSumP) {
    return sumP >= minSumP && energy < minEnergyOverP * sumP;
  }

  // A Jet hypothesis without the track and the footprint of one Electron hypothesis of its tracks. One track left
  // makes it a recovery hypothesis of that track.
  struct JetVariant {
    std::vector<int> tracks;
    std::vector<unsigned int> vertices;
    std::vector<float> multiplicities;
    float score;
  };

  // For each jet and each Electron hypothesis of one of its tracks (electronFootprints[track]: the layer clusters of
  // each Electron hypothesis of the track): the jet without that track, on its footprint without the layer clusters of
  // the Electron footprint. Two tracks or more left give a jet variant when jetEnergyTooLow with minJetEnergyOverP
  // and minJetSumP is false, scored by the balance of the energy and the summed momentum. One track left gives a
  // recovery variant when the energy is in the recovery band of the expected deposit of the track, with the score of a
  // recovery hypothesis. A variant with the tracks and the layer clusters of an earlier one is not repeated. lcEnergy
  // and trackP are indexed by layer cluster and by track.
  std::vector<JetVariant> jetVariantsWithoutElectrons(
      const std::vector<JetFootprint> &jets,
      const std::vector<std::vector<std::vector<unsigned int>>> &electronFootprints,
      std::span<const double> lcEnergy,
      std::span<const double> trackP,
      const ExpectedDeposit &deposit,
      float minJetEnergyOverP,
      float minJetSumP);

  // The members of each jet region below nFootprint: the footprint tracksters. The region producer concatenates its
  // inputs, and its first input holds the nFootprint footprint tracksters.
  std::vector<std::vector<unsigned int>> footprintRegions(const std::vector<std::vector<unsigned int>> &regions,
                                                          std::size_t nFootprint);

  // A Jet hypothesis of a jet region: its tracks, its footprint tracksters and its score.
  struct RegionJet {
    std::vector<int> tracks;
    std::vector<unsigned int> tracksters;
    float score;
  };

  // The Jet hypotheses of the jet regions. regions[r] holds the member tracksters of region r; trackRegion[t] is the
  // region that track t points into (-1: none). A region with at least two tracks gives one hypothesis on its footprint
  // (its members), unless jetEnergyTooLow with minJetEnergyOverP and minJetSumP, scored by the balance of the
  // footprint raw energy and the summed momentum; no hypothesis when the balance is not positive. trackP and
  // tracksterEnergy are indexed by track and by trackster.
  std::vector<RegionJet> regionJets(const std::vector<std::vector<unsigned int>> &regions,
                                    const std::vector<int> &trackRegion,
                                    std::span<const float> trackP,
                                    std::span<const float> tracksterEnergy,
                                    float minJetEnergyOverP,
                                    float minJetSumP);

}  // namespace ticl

#endif
