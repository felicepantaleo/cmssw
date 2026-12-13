#ifndef RecoTICL_Interpretation_CandidateArbitration_h
#define RecoTICL_Interpretation_CandidateArbitration_h

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "DataFormats/GsfTrackReco/interface/GsfTrack.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "RecoTICL/Interpretation/interface/ExpectedDeposit.h"

namespace ticl {

  // Trackster energy resolution sigma/E = sqrt(S^2/E + C^2), with the EM or the hadronic terms.
  struct TracksterResolution {
    float emStochastic;
    float emConstant;
    float hadStochastic;
    float hadConstant;
    // Energy error of a trackster that measures the energy e.
    float error(bool hadronic, float e) const;
  };

  struct EnergyWithError {
    float energy;
    float sigma;
  };

  // Energy and error of a hadronic trackster from the 16, 50 and 84% quantiles q of its true energy over its regressed
  // energy: regressedEnergy x q50 and regressedEnergy x |q84 - q16| / 2.
  EnergyWithError calibratedEnergy(float regressedEnergy, std::span<const float, 3> q);

  // Energy of a track (p, sigmaP, mass) on a trackster with its regressed energy and the resolution at the track energy:
  // the inverse-variance mean when they agree within nSigma combined errors (compatible), else the track energy.
  struct CombinedEnergy {
    float energy;
    bool compatible;
  };
  CombinedEnergy combinedEnergy(
      float p, float sigmaP, float mass, const Trackster &ts, const TracksterResolution &resolution, float nSigma);

  // A charged hadron that shares the energy of a trackster with the other charged hadrons on it: its candidate, its
  // track energy and variance, and the energy and variance of the claim trackster of its track (0 when none).
  struct ChargedOnTrackster {
    std::size_t candidate;
    float energy;
    float variance;
    bool jetMember;
    float claimEnergy;
    float claimVariance;
  };

  // Energy of a trackster that charged hadrons share: calibrated (else regressed) plus the claim energies. Error: the
  // calibrated error with the claim variances, else the resolution at the sum of the track energies.
  EnergyWithError sharedTracksterEnergy(const Trackster &ts,
                                        const std::optional<EnergyWithError> &calibrated,
                                        std::span<const ChargedOnTrackster> charged,
                                        const TracksterResolution &resolution);

  // Energies of the charged hadrons on a trackster: when their sum agrees with it within nSigma, each takes a share of
  // the difference in proportion to its variance (combined), unless one falls below minEnergy; else they do not change.
  struct SharedEnergies {
    std::vector<float> energies;
    bool combined;
  };
  SharedEnergies shareTracksterEnergy(std::span<const ChargedOnTrackster> charged,
                                      EnergyWithError trackster,
                                      float nSigma,
                                      float minEnergy);

  // The total energy of a trackster that holds charged candidates and the energy that they take from it. With rawScale,
  // the energy is the raw energy and the given energy is the sum of the expected raw deposits of the tracks.
  struct TracksterEnergyBalance {
    float energy = 0.f;
    float given = 0.f;
    bool rawScale = false;
  };

  // Jet+Track balance of a trackster: its raw energy against the energy already given plus the expected raw deposits
  // of its charged hadrons.
  TracksterEnergyBalance rawDepositBalance(const Trackster &ts,
                                           std::span<const ChargedOnTrackster> charged,
                                           const ExpectedDeposit &deposit,
                                           float given);

  // A charged hadron is unreliable when its momentum error is above minSigmaP [GeV] and above minRelSigmaP times its
  // energy. A corrected energy is at least minEnergy.
  struct UnreliableTrackParameters {
    float minSigmaP;
    float minRelSigmaP;
    float maxDepositFraction;
    float minEnergy;
  };

  // Energies of a group of charged hadrons (variance: momentum error squared). When rawEnergy is below
  // maxDepositFraction of the expected deposits, the eligible unreliable hadrons, largest error first, take the energy
  // in [minEnergy, energy] that balances the deposits with rawEnergy, until they balance.
  std::vector<float> unreliableTrackEnergies(std::span<const ChargedOnTrackster> charged,
                                             const std::vector<bool> &eligible,
                                             float rawEnergy,
                                             const ExpectedDeposit &deposit,
                                             const UnreliableTrackParameters &parameters);

  // Absorbed fractions of the raw energies nearbyRaw of the neutral tracksters near a group, nearest first. When
  // rawEnergy plus their sum reaches confirmFraction of the expected deposits, they give their energy in order until
  // rawEnergy plus the absorbed energy equals the expected deposits; the last one can give a part. Else no value.
  std::optional<std::vector<float>> absorbedNeutralFractions(std::span<const float> nearbyRaw,
                                                             float rawEnergy,
                                                             float expected,
                                                             float confirmFraction);

  // Total energy of a trackster that charged hadrons share: the regressed energy plus the claim energies. The
  // calibrated energy of sharedTracksterEnergy estimates the charged part only.
  float sharedTracksterTotalEnergy(const Trackster &ts, std::span<const ChargedOnTrackster> charged);

  // Energy of the neutral residual of a trackster: energy - given when it is at least max(floor, fraction x energy).
  std::optional<float> neutralResidualEnergy(const TracksterEnergyBalance &balance, float floor, float fraction);

  // Energy scale of a neutral candidate (e, pt): 1 when shareMinPt > 0 and pt >= shareMinPt, else share. No value
  // when the scaled energy is not positive or below minEnergy: the candidate is not produced.
  std::optional<float> neutralEnergyScale(float e, float pt, float share, float shareMinPt, float minEnergy);

  // The nearest GSF track to the track in (eta, phi), with the charge of the track, within maxDeltaR and not used;
  // -1 when none.
  int matchGsfTrack(const reco::Track &track,
                    const std::vector<reco::GsfTrack> &gsfTracks,
                    const std::vector<bool> &used,
                    float maxDeltaR);

  // Candidate candidateIndex[i] holds the rebuilt trackster ptrOf(i) alone, with raw energy rawEnergies[i]. Every other
  // candidate that holds tracksters then holds none and has raw energy 0.
  template <typename PtrOf>
  void setCandidateTracksters(std::vector<TICLCandidate> &candidates,
                              const std::vector<int> &candidateIndex,
                              const std::vector<float> &rawEnergies,
                              PtrOf &&ptrOf) {
    for (auto &cand : candidates) {
      if (cand.tracksters().empty())
        continue;
      cand.setTracksters({});
      cand.setRawEnergy(0.f);
    }
    for (std::size_t i = 0; i < candidateIndex.size(); ++i) {
      auto &cand = candidates[candidateIndex[i]];
      cand.setTracksters({ptrOf(i)});
      cand.setRawEnergy(rawEnergies[i]);
    }
  }

  // Removes the candidates without track and without trackster. Returns the index before the removal of each kept
  // candidate.
  std::vector<std::size_t> removeEmptyCandidates(std::vector<TICLCandidate> &candidates);

}  // namespace ticl

#endif
