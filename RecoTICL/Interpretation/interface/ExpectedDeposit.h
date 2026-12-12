#ifndef RecoTICL_Interpretation_ExpectedDeposit_h
#define RecoTICL_Interpretation_ExpectedDeposit_h

#include <algorithm>
#include <cmath>

namespace ticl {

  // Expected raw HGCAL deposit of a charged hadron of momentum p [GeV], (response + logSlope ln p) p, and the band
  // [minFraction, maxFraction] x deposit of the raw energy of a recovery footprint.
  struct ExpectedDeposit {
    float response;
    float logSlope;
    float minFraction;
    float maxFraction;

    float operator()(float p) const {
      if (logSlope == 0.f)
        return response * p;
      return (response + logSlope * std::log(p)) * p;
    }
    // The momentum in [pMin, pMax] whose expected deposit is deposit: pMin at or below the deposit of pMin, pMax at or
    // above the deposit of pMax. Requires response > 0, logSlope >= 0 and pMin above exp(-1 - response / logSlope),
    // where the deposit increases with p.
    float inverse(float deposit, float pMin, float pMax) const {
      if (!(deposit > (*this)(pMin)))
        return pMin;
      if (!(deposit < (*this)(pMax)))
        return pMax;
      if (logSlope == 0.f)
        return deposit / response;
      constexpr int kBisections = 40;
      float low = pMin, high = pMax;
      for (int i = 0; i < kBisections; ++i) {
        const float mid = 0.5f * (low + high);
        ((*this)(mid) < deposit ? low : high) = mid;
      }
      return 0.5f * (low + high);
    }
    bool inRecoveryBand(float energy, float deposit) const {
      return !(energy < minFraction * deposit || energy > maxFraction * deposit);
    }
    // 1 when the energy equals the deposit, towards 0 away from it.
    static float score(float energy, float deposit) {
      return 1.f - std::abs(energy - deposit) / std::max(energy, deposit);
    }
  };

}  // namespace ticl

#endif
