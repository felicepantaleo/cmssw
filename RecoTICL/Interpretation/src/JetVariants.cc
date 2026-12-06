#include "RecoTICL/Interpretation/interface/JetVariants.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace ticl {

  std::vector<JetVariant> jetVariantsWithoutElectrons(
      const std::vector<JetFootprint> &jets,
      const std::vector<std::vector<std::vector<unsigned int>>> &electronFootprints,
      std::span<const double> lcEnergy,
      std::span<const double> trackP,
      const ExpectedDeposit &deposit,
      float minJetEnergyOverP,
      float minJetSumP) {
    std::vector<JetVariant> variants;
    std::set<std::pair<std::vector<int>, std::vector<unsigned int>>> seen;
    std::vector<bool> removed(lcEnergy.size(), false);
    for (const auto &jet : jets) {
      for (const int iElectronTrack : jet.tracks) {
        for (const auto &electronFootprint : electronFootprints[iElectronTrack]) {
          for (auto v : electronFootprint)
            removed[v] = true;
          JetVariant variant;
          float energy = 0.f;
          for (size_t k = 0; k < jet.vertices.size(); ++k) {
            const auto v = jet.vertices[k];
            if (removed[v])
              continue;
            variant.vertices.push_back(v);
            variant.multiplicities.push_back(jet.multiplicities[k]);
            energy += lcEnergy[v] / jet.multiplicities[k];
          }
          for (auto v : electronFootprint)
            removed[v] = false;

          float sumP = 0.f;
          for (const int iTk : jet.tracks)
            if (iTk != iElectronTrack) {
              variant.tracks.push_back(iTk);
              sumP += trackP[iTk];
            }
          if (!(energy > 0.f) || !(sumP > 0.f))
            continue;
          if (variant.tracks.size() >= 2) {
            if (jetEnergyTooLow(energy, sumP, minJetEnergyOverP, minJetSumP))
              continue;
            variant.score = 1.f - std::abs(energy - sumP) / std::max(energy, sumP);
          } else {
            const float expected = deposit(sumP);
            if (!deposit.inRecoveryBand(energy, expected))
              continue;
            variant.score = ExpectedDeposit::score(energy, expected);
          }
          std::pair<std::vector<int>, std::vector<unsigned int>> key(variant.tracks, variant.vertices);
          std::sort(key.first.begin(), key.first.end());
          std::sort(key.second.begin(), key.second.end());
          if (!seen.insert(std::move(key)).second)
            continue;
          variants.push_back(std::move(variant));
        }
      }
    }
    return variants;
  }

  std::vector<std::vector<unsigned int>> footprintRegions(const std::vector<std::vector<unsigned int>> &regions,
                                                          std::size_t nFootprint) {
    std::vector<std::vector<unsigned int>> out;
    out.reserve(regions.size());
    for (auto const &members : regions) {
      auto &r = out.emplace_back();
      for (auto i : members)
        if (i < nFootprint)
          r.push_back(i);
    }
    return out;
  }

  std::vector<RegionJet> regionJets(const std::vector<std::vector<unsigned int>> &regions,
                                    const std::vector<int> &trackRegion,
                                    std::span<const float> trackP,
                                    std::span<const float> tracksterEnergy,
                                    float minJetEnergyOverP,
                                    float minJetSumP) {
    std::vector<std::vector<int>> tracks(regions.size());
    for (std::size_t t = 0; t < trackRegion.size(); ++t)
      if (trackRegion[t] >= 0)
        tracks[trackRegion[t]].push_back(static_cast<int>(t));
    std::vector<RegionJet> jets;
    for (std::size_t r = 0; r < regions.size(); ++r) {
      if (tracks[r].size() < 2 || regions[r].empty())
        continue;
      float sumP = 0.f;
      for (int t : tracks[r])
        sumP += trackP[t];
      float e = 0.f;
      for (auto i : regions[r])
        e += tracksterEnergy[i];
      if (jetEnergyTooLow(e, sumP, minJetEnergyOverP, minJetSumP))
        continue;
      const float balance = 1.f - std::abs(e - sumP) / std::max(e, sumP);
      if (balance <= 0.f)
        continue;
      jets.push_back({tracks[r], regions[r], balance});
    }
    return jets;
  }

}  // namespace ticl
