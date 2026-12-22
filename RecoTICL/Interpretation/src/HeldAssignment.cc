#include "RecoTICL/Interpretation/interface/HeldAssignment.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <numeric>
#include <utility>

#include "DataFormats/Math/interface/libminifloat.h"
#include "FWCore/Utilities/interface/Exception.h"

// The arithmetic is in double precision, and in single precision where both operands are single. The sums over the
// holders run in the order of the inputs; the sums over the neighbours run in the order of the cells.
namespace {
  constexpr double kReach = 15.;  // largest distance of a layer cluster from the axis of a candidate, cm
  constexpr double kMinPt = 0.5;  // smallest pT of a candidate that takes layer clusters, GeV
  constexpr double kRadius = 8.;  // radius of the neighbourhood of a layer cluster in (x, y, z / 2), cm
  constexpr double kZScale = 0.5;
  constexpr double kSpeedOfLight = 29.9792458;  // cm/ns
  constexpr int kDepthBins = 64;                // bins of 6 cm in |z| from 320 cm
  constexpr std::array<double, 3> kDepthQuantiles{{0.1, 0.5, 0.9}};
  constexpr double kMaxCells = 1e7;  // largest number of cells of the grid of the held layer clusters

  double sign(double v) { return (v > 0.) - (v < 0.); }
  double squared(double v) { return v * v; }

  // a - b c in single precision with the product rounded before the subtraction (no fused multiply-add).
  float subtractProduct(float a, float b, float c) {
    volatile float product = b * c;
    return a - product;
  }
}  // namespace

namespace ticl::heldAssignment {

  float reducedPrecision(double value) {
    return MiniFloatConverter::reduceMantissaToNbits<14>(static_cast<float>(value));
  }

  Features::Features(Inputs const& in)
      : in_(in), nL_(in.lcEnergy.size()), nC_(in.candidateEnergy.size()), nT_(in.tsRawEnergy.size()) {
    const auto nH = in.holderCandidate.size();
    auto sameSize = [](std::size_t size, std::initializer_list<std::size_t> columns, const char* group) {
      if (std::any_of(columns.begin(), columns.end(), [size](std::size_t column) { return column != size; }))
        throw cms::Exception("HeldAssignment") << "the columns of the " << group << " have different sizes";
    };
    sameSize(nL_,
             {in.lcX.size(),
              in.lcY.size(),
              in.lcZ.size(),
              in.lcTime.size(),
              in.lcTimeError.size(),
              in.lcCells.size(),
              in.lcHadronic.size(),
              in.lcSilicon.size(),
              in.lcUsable.size(),
              in.lcTrackster.size()},
             "layer clusters");
    sameSize(nT_,
             {in.tsRawEmEnergy.size(),
              in.tsX.size(),
              in.tsY.size(),
              in.tsZ.size(),
              in.tsEmProbability.size(),
              in.tsHadProbability.size()},
             "tracksters");
    sameSize(in.trackKey.size(),
             {in.trackP.size(),
              in.trackPError.size(),
              in.trackX.size(),
              in.trackY.size(),
              in.trackZ.size(),
              in.trackDxDz.size(),
              in.trackDyDz.size()},
             "tracks");
    sameSize(nC_, {in.candidatePt.size(), in.candidatePdgId.size(), in.candidateTrack.size()}, "candidates");
    sameSize(nH, {in.holderLayerCluster.size(), in.holderFraction.size()}, "holders");
    e_.assign(in.lcEnergy.begin(), in.lcEnergy.end());
    x_.assign(in.lcX.begin(), in.lcX.end());
    y_.assign(in.lcY.begin(), in.lcY.end());
    z_.assign(in.lcZ.begin(), in.lcZ.end());

    // Time of each layer cluster without the flight from the origin, and its depth bin.
    time_.assign(nL_, 0.);
    timeInverseVariance_.assign(nL_, 0.);
    hasTime_.assign(nL_, 0);
    depthBin_.resize(nL_);
    for (std::size_t l = 0; l < nL_; ++l) {
      if (const double error = in.lcTimeError[l]; error > 0.) {
        hasTime_[l] = 1;
        time_[l] = in.lcTime[l] - std::sqrt(x_[l] * x_[l] + y_[l] * y_[l] + z_[l] * z_[l]) / kSpeedOfLight;
        timeInverseVariance_[l] = 1. / squared(std::max(error, .02));
      }
      // a position that is not finite is refused below for a held layer cluster
      depthBin_[l] =
          std::isfinite(z_[l])
              ? static_cast<uint8_t>(std::clamp(std::floor((std::abs(z_[l]) - 320.) / 6.), 0., kDepthBins - 1.))
              : 0;
    }

    // Sums over the holders of each candidate.
    holderEnergy_.resize(nH);
    energy_.assign(nC_, 0.);
    hadEnergy_.assign(nC_, 0.);
    timeWeight_.assign(nC_, 0.);
    timeSum_.assign(nC_, 0.);
    depthEnergy_.assign(nC_ * kDepthBins, 0.);
    nHolders_.assign(nC_, 0);
    std::vector<double> sumX(nC_, 0.), sumY(nC_, 0.), sumZ(nC_, 0.);
    holderStart_.assign(nL_ + 1, 0);
    for (std::size_t h = 0; h < nH; ++h) {
      const auto c = static_cast<std::size_t>(in.holderCandidate[h]);
      const auto l = static_cast<std::size_t>(in.holderLayerCluster[h]);
      if (c >= nC_ || l >= nL_)
        throw cms::Exception("HeldAssignment") << "holder " << h << " is out of range";
      const double f = in.holderFraction[h];
      const double w = f * e_[l];
      holderEnergy_[h] = w;
      energy_[c] += w;
      sumX[c] += w * x_[l];
      sumY[c] += w * y_[l];
      sumZ[c] += w * z_[l];
      hadEnergy_[c] += w * in.lcHadronic[l];
      timeWeight_[c] += f * timeInverseVariance_[l];
      timeSum_[c] += f * (timeInverseVariance_[l] * time_[l]);
      depthEnergy_[c * kDepthBins + depthBin_[l]] += w;
      ++nHolders_[c];
      ++holderStart_[l + 1];
    }
    for (std::size_t l = 0; l < nL_; ++l) {
      if (holderStart_[l + 1] > 0) {
        if (!std::isfinite(x_[l]) || !std::isfinite(y_[l]) || !std::isfinite(z_[l]))
          throw cms::Exception("HeldAssignment") << "the position of the held layer cluster " << l << " is not finite";
        held_.push_back(static_cast<int>(l));
      }
      holderStart_[l + 1] += holderStart_[l];
    }
    holderOrder_.resize(nH);
    {
      auto next = holderStart_;
      for (std::size_t h = 0; h < nH; ++h)
        holderOrder_[next[in.holderLayerCluster[h]]++] = h;
    }

    // Axis of each candidate: the track at the HGCAL front, or for a neutral candidate the line from the origin
    // through the barycentre of its layer clusters.
    std::unordered_map<int, int> rowOfTrack;
    for (std::size_t t = 0; t < in.trackKey.size(); ++t)
      rowOfTrack[in.trackKey[t]] = static_cast<int>(t);
    axis_.assign(nC_, {{0., 0., 0., 0.}});
    barycentreZ_.resize(nC_);
    trackRow_.assign(nC_, -1);
    momentum_.resize(nC_);
    trackMomentum_.resize(nC_);
    momentumError_.resize(nC_);
    for (std::size_t c = 0; c < nC_; ++c) {
      const double norm = std::max(energy_[c], 1e-9);
      const double bx = sumX[c] / norm, by = sumY[c] / norm, bz = sumZ[c] / norm;
      barycentreZ_[c] = bz;
      const bool hasTrack = in.candidateTrack[c] >= 0;
      bool usable = false;
      double side = 0.;
      if (hasTrack) {
        if (const auto row = rowOfTrack.find(in.candidateTrack[c]); row != rowOfTrack.end()) {
          const int t = row->second;
          trackRow_[c] = t;
          const float dx = in.trackDxDz[t], dy = in.trackDyDz[t], zt = in.trackZ[t];
          const float x0 = subtractProduct(in.trackX[t], dx, zt), y0 = subtractProduct(in.trackY[t], dy, zt);
          axis_[c] = {{dx, dy, x0, y0}};
          usable = true;
          side = sign(zt);
        }
      } else {
        side = sign(bz);
        if (energy_[c] > 0. && std::abs(bz) > 1.) {
          axis_[c] = {{bx / bz, by / bz, 0., 0.}};
          usable = true;
        }
      }
      if (usable && in.candidatePt[c] >= kMinPt && side != 0.)
        seeds_[side > 0. ? 1 : 0].push_back(static_cast<int>(c));
      const int t = trackRow_[c];
      momentum_[c] = t >= 0 ? in.trackP[t] : std::max(in.candidateEnergy[c], 1e-3f);
      trackMomentum_[c] = t >= 0 ? in.trackP[t] : 0.f;
      momentumError_[c] = (t >= 0 ? in.trackPError[t] : 0.f) / std::max(momentum_[c], 1e-3f);
    }

    // Energy-weighted squared distance of the layer clusters of each candidate from its axis.
    spread_.assign(nC_, 0.);
    for (std::size_t h = 0; h < nH; ++h) {
      const int c = in.holderCandidate[h], l = in.holderLayerCluster[h];
      auto const& a = axis_[c];
      spread_[c] += holderEnergy_[h] * (squared(a[0] * z_[l] + a[2] - x_[l]) + squared(a[1] * z_[l] + a[3] - y_[l]));
    }

    // Energy of each final trackster in each candidate, its held energy and the number of candidates that share it.
    tracksterHeldEnergy_.assign(nT_, 0.);
    tracksterCandidates_.assign(nT_, 0);
    for (std::size_t h = 0; h < nH; ++h) {
      const int t = in.lcTrackster[in.holderLayerCluster[h]];
      if (t < 0)
        continue;
      const auto [it, isNew] =
          tracksterEnergyInCandidate_.try_emplace(static_cast<uint64_t>(t) * nC_ + in.holderCandidate[h], 0.);
      it->second += holderEnergy_[h];
      if (isNew)
        ++tracksterCandidates_[t];
    }
    for (const int l : held_)
      if (const int t = in.lcTrackster[l]; t >= 0)
        tracksterHeldEnergy_[t] += e_[l];
    for (auto& energy : tracksterHeldEnergy_)
      energy = std::max(energy, 1e-9);

    // Depth of each candidate: |z| where the cumulative energy of its layer clusters reaches 10, 50 and 90%. A
    // candidate without layer clusters has no depth of its own: it gets the largest |z| of the previous candidate that
    // has layer clusters, or the smallest |z| of the first one when there is no previous one.
    depth_.assign(nC_, {{0., 0., 0.}});
    if (nH > 0) {
      std::vector<uint32_t> order(nH);
      std::iota(order.begin(), order.end(), 0u);
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (in.holderCandidate[a] != in.holderCandidate[b])
          return in.holderCandidate[a] < in.holderCandidate[b];
        return std::abs(z_[in.holderLayerCluster[a]]) < std::abs(z_[in.holderLayerCluster[b]]);
      });
      std::vector<double> cumulative(nH);
      double sum = 0.;
      for (std::size_t k = 0; k < nH; ++k)
        cumulative[k] = sum += holderEnergy_[order[k]];
      std::size_t k = 0;
      for (std::size_t c = 0; c < nC_; ++c) {
        while (k < nH && static_cast<std::size_t>(in.holderCandidate[order[k]]) < c)
          ++k;
        const double base = k == 0 ? 0. : cumulative[k - 1];
        for (std::size_t q = 0; q < kDepthQuantiles.size(); ++q) {
          const double target = base + kDepthQuantiles[q] * energy_[c] * (1. - 1e-9);
          const std::size_t at = std::lower_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin();
          depth_[c][q] = std::abs(z_[in.holderLayerCluster[order[std::min(at, nH - 1)]]]);
        }
      }
    }

    // Held layer clusters in cells of side kRadius.
    if (!held_.empty()) {
      std::array<double, 3> high{};
      for (std::size_t k = 0; k < held_.size(); ++k) {
        const int l = held_[k];
        const std::array<double, 3> point{{x_[l], y_[l], kZScale * z_[l]}};
        for (int d = 0; d < 3; ++d) {
          cellOrigin_[d] = k == 0 ? point[d] : std::min(cellOrigin_[d], point[d]);
          high[d] = k == 0 ? point[d] : std::max(high[d], point[d]);
        }
      }
      std::array<double, 3> cells;
      for (int d = 0; d < 3; ++d)
        cells[d] = std::floor((high[d] - cellOrigin_[d]) / kRadius) + 1.;
      if (cells[0] * cells[1] * cells[2] > kMaxCells)
        throw cms::Exception("HeldAssignment") << "the held layer clusters need " << cells[0] << " x " << cells[1]
                                               << " x " << cells[2] << " cells, more than " << kMaxCells;
      for (int d = 0; d < 3; ++d)
        cells_[d] = static_cast<int>(cells[d]);
      auto cellOf = [&](int l) {
        const auto i = static_cast<std::size_t>((x_[l] - cellOrigin_[0]) / kRadius);
        const auto j = static_cast<std::size_t>((y_[l] - cellOrigin_[1]) / kRadius);
        const auto k = static_cast<std::size_t>((kZScale * z_[l] - cellOrigin_[2]) / kRadius);
        return (i * cells_[1] + j) * cells_[2] + k;
      };
      cellStart_.assign(static_cast<std::size_t>(cells_[0]) * cells_[1] * cells_[2] + 1, 0);
      for (const int l : held_)
        ++cellStart_[cellOf(l) + 1];
      std::partial_sum(cellStart_.begin(), cellStart_.end(), cellStart_.begin());
      cellContent_.resize(held_.size());
      auto next = cellStart_;
      for (const int l : held_)
        cellContent_[next[cellOf(l)]++] = l;
    }
  }

  double Features::holderFraction(int layerCluster, int candidate) const {
    for (auto k = holderStart_[layerCluster]; k < holderStart_[layerCluster + 1]; ++k)
      if (in_.holderCandidate[holderOrder_[k]] == candidate)
        return in_.holderFraction[holderOrder_[k]];
    return 0.;
  }

  double Features::tracksterShare(int trackster, int candidate) const {
    const auto it = tracksterEnergyInCandidate_.find(static_cast<uint64_t>(trackster) * nC_ + candidate);
    return it == tracksterEnergyInCandidate_.end() ? 0. : it->second / tracksterHeldEnergy_[trackster];
  }

  std::size_t Features::fill(std::size_t first, std::size_t last, std::size_t maxPairs, Batch& batch) const {
    batch.clear();
    std::vector<std::pair<double, int>> near;  // distance from the axis, candidate
    // Energy of the neighbours of the layer cluster in each candidate: sum, sum weighted by 1 / (distance + 0.5 cm)^2,
    // and the smallest distance of a neighbour of which the candidate holds more than 30%.
    std::vector<double> nearEnergy(nC_, 0.), nearDensity(nC_, 0.), nearDistance(nC_, kRadius);
    std::vector<int> touched;
    std::vector<double> held, own, share;
    std::vector<uint32_t> order, densityRank;

    auto energyOverMomentum = [&](int c, double added) {
      return trackMomentum_[c] > 0.f
                 ? std::min((energy_[c] + added) / static_cast<double>(std::max(trackMomentum_[c], 1e-3f)), 10.)
                 : -1.;
    };

    std::size_t end = first;
    for (; end < last; ++end) {
      const std::size_t i = end;
      const int l = held_[i];
      const double e = e_[l], x = x_[l], y = y_[l], z = z_[l];

      // Candidates of the same endcap with the axis within kReach, nearest first.
      near.clear();
      if (z != 0.)
        for (const int c : seeds_[z > 0. ? 1 : 0]) {
          auto const& a = axis_[c];
          const double dx = a[0] * z + a[2] - x, dy = a[1] * z + a[3] - y;
          if (std::abs(dx) >= kReach || std::abs(dy) >= kReach)
            continue;
          if (const double d = std::hypot(dx, dy); d < kReach)
            near.emplace_back(d, c);
        }
      if (near.empty())
        continue;
      const std::size_t n = near.size();
      if (!batch.group.empty() && batch.group.size() + n > maxPairs)
        break;
      std::stable_sort(near.begin(), near.end(), [](auto const& a, auto const& b) { return a.first < b.first; });

      // Held neighbours of the layer cluster.
      double neighbourEnergy = 0., neighbourDensity = 0.;
      const std::array<double, 3> point{{x, y, kZScale * z}};
      std::array<int, 3> low, high;
      for (int d = 0; d < 3; ++d) {
        const int cell = static_cast<int>((point[d] - cellOrigin_[d]) / kRadius);
        low[d] = std::max(cell - 1, 0);
        high[d] = std::min(cell + 1, cells_[d] - 1);
      }
      for (int ci = low[0]; ci <= high[0]; ++ci)
        for (int cj = low[1]; cj <= high[1]; ++cj) {
          const auto row = (static_cast<std::size_t>(ci) * cells_[1] + cj) * cells_[2];
          for (auto k = cellStart_[row + low[2]]; k < cellStart_[row + high[2] + 1]; ++k) {
            const int j = cellContent_[k];
            if (j == l)
              continue;
            const double dx = x - x_[j], dy = y - y_[j], dz = point[2] - kZScale * z_[j];
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > kRadius * kRadius)
              continue;
            const double d = std::sqrt(d2), weight = 1. / squared(d + .5);
            neighbourEnergy += e_[j];
            neighbourDensity += e_[j] * weight;
            for (auto m = holderStart_[j]; m < holderStart_[j + 1]; ++m) {
              const auto h = holderOrder_[m];
              const int c = in_.holderCandidate[h];
              if (nearEnergy[c] == 0. && nearDensity[c] == 0. && nearDistance[c] == kRadius)
                touched.push_back(c);
              nearEnergy[c] += holderEnergy_[h];
              nearDensity[c] += holderEnergy_[h] * weight;
              nearDistance[c] = std::min(nearDistance[c], in_.holderFraction[h] > .3 ? d : kRadius);
            }
          }
        }

      held.resize(n);
      own.resize(n);
      share.resize(n);
      order.resize(n);
      densityRank.resize(n);
      double trackMomentumSum = 0.;
      for (std::size_t k = 0; k < n; ++k) {
        const int c = near[k].second;
        held[k] = holderFraction(l, c);
        own[k] = held[k] * e;
        share[k] = nearDensity[c] / std::max(neighbourDensity, 1e-9);
        trackMomentumSum += in_.candidateTrack[c] >= 0 ? momentum_[c] : 0.f;
        order[k] = k;
      }
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return nearDensity[near[a].second] > nearDensity[near[b].second];
      });
      for (std::size_t r = 0; r < n; ++r)
        densityRank[order[r]] = r;

      const int t = in_.lcTrackster[l];
      const bool has = t >= 0;
      const double raw = has ? std::max(static_cast<double>(in_.tsRawEnergy[t]), 1e-3) : 1.;
      const double logEnergy = std::log(std::max(e, 1e-3));
      const double tx = has ? in_.tsX[t] : x, ty = has ? in_.tsY[t] : y, tz = has ? in_.tsZ[t] : z;
      const double timeError = in_.lcTimeError[l];
      const int bin = depthBin_[l];

      for (std::size_t k = 0; k < n; ++k) {
        const auto [d, c] = near[k];
        auto const& a = axis_[c];
        const double candidateEnergy = energy_[c];
        const float p = momentum_[c];
        const double shareOfTrackster = has ? tracksterShare(t, c) : 0.;
        const double bz = candidateEnergy > 0. ? barycentreZ_[c] : 0.;
        const double rest = std::max(candidateEnergy - own[k], 0.);
        // time of the layer cluster against the mean time of the rest of the candidate
        const double ownWeight = own[k] / std::max(e, 1e-9) * timeInverseVariance_[l];
        const double restWeight = std::max(timeWeight_[c] - ownWeight, 0.);
        const bool bothTimes = hasTime_[l] && restWeight > 1.;
        const double timeDifference =
            bothTimes ? time_[l] - (timeSum_[c] - ownWeight * time_[l]) / std::max(restWeight, 1e-9) : 0.;
        const double* depthEnergy = &depthEnergy_[static_cast<std::size_t>(c) * kDepthBins];
        const double energyAtDepth = depthEnergy[bin] + (bin > 0 ? depthEnergy[bin - 1] : 0.) +
                                     (bin < kDepthBins - 1 ? depthEnergy[bin + 1] : 0.) - own[k];
        const double rms = std::sqrt(std::max(spread_[c] - own[k] * (d * d), 0.) / std::max(rest, 1e-6));
        // rival: the nearest candidate; for the nearest candidate, the second one
        const bool hasRival = n > 1;
        const std::size_t rival = k == 0 ? std::min<std::size_t>(1, n - 1) : 0;
        const int r = near[rival].second;
        const int pdgId = std::abs(in_.candidatePdgId[c]);

        const std::array<double, kFeatures> row{{
            logEnergy,
            std::abs(z),
            std::hypot(x, y),
            std::log(static_cast<double>(std::max(in_.lcCells[l], 1))),
            static_cast<double>(in_.lcSilicon[l]),
            static_cast<double>(in_.lcHadronic[l]),
            static_cast<double>(in_.lcUsable[l]),
            has ? std::log(raw) : logEnergy,
            (has ? in_.tsRawEmEnergy[t] : 0.f) / raw,
            has ? in_.tsEmProbability[t] : 0.f,
            has ? in_.tsHadProbability[t] : 0.f,
            has ? static_cast<double>(tracksterCandidates_[t]) : 0.,
            e / (has ? raw : std::max(e, 1e-3)),
            d,
            a[0] * z + a[2] - x,
            a[1] * z + a[3] - y,
            in_.candidateTrack[c] >= 0 ? 1. : 0.,
            std::log(std::max(p, 1e-3f)),
            momentumError_[c],
            std::log(std::max(candidateEnergy, 1e-3)),
            std::min(candidateEnergy / static_cast<double>(std::max(p, 1e-3f)), 10.),
            held[k] > 0. ? 1. : 0.,
            shareOfTrackster > 0. ? 1. : 0.,
            held[k],
            std::min(std::hypot(a[0] * tz + a[2] - tx, a[1] * tz + a[3] - ty), 100.),
            std::abs(z) - std::abs(bz),
            static_cast<double>(k),
            static_cast<double>(n),
            trackMomentumSum,
            k == 0 ? (n > 1 ? near[1].first : kReach) : near[0].first,
            pdgId == 11 || pdgId == 22 ? 1. : 0.,
            std::abs(bz),
            // neighbours
            nearDistance[c],
            std::log(nearEnergy[c] + 1e-2),
            nearEnergy[c] / std::max(neighbourEnergy, 1e-6),
            std::min(static_cast<double>(densityRank[k]), 20.),
            share[k],
            // time
            hasTime_[l] ? 1. : 0.,
            bothTimes ? 1. : 0.,
            std::clamp(timeDifference, -1., 1.),
            bothTimes ? std::clamp(timeDifference /
                                       std::sqrt(squared(std::max(timeError, .02)) + 1. / std::max(restWeight, 1e-9)),
                                   -20.,
                                   20.)
                      : 0.,
            // depth and width of the candidate
            depth_[c][0],
            depth_[c][1],
            depth_[c][2],
            std::abs(z) - depth_[c][0],
            std::log(std::max(energyAtDepth, 0.) + 1e-2),
            std::min(rms, 30.),
            std::min(d / (rms + .5), 20.),
            std::log(nHolders_[c] + 1.),
            hadEnergy_[c] / std::max(candidateEnergy, 1e-6),
            // the candidate and its rival
            shareOfTrackster,
            hasRival ? std::log(std::max(trackMomentum_[r], 1e-2f)) : -5.f,
            hasRival ? energyOverMomentum(r, 0.) : -2.,
            hasRival && trackMomentum_[r] > 0.f ? 1. : 0.,
            energyOverMomentum(c, e - own[k]),
            hasRival ? energyOverMomentum(r, e - own[rival]) : -2.,
            hasRival ? near[rival].first : 2. * kReach,
            hasRival ? share[rival] : 0.,
        }};
        batch.group.push_back(i - first);
        batch.candidate.push_back(c);
        for (const double value : row)
          batch.features.push_back(static_cast<float>(value));
      }

      for (const int c : touched) {
        nearEnergy[c] = 0.;
        nearDensity[c] = 0.;
        nearDistance[c] = kRadius;
      }
      touched.clear();
    }
    batch.groups = static_cast<int64_t>(end - first);
    return end;
  }

  void Features::selectMoves(std::size_t first,
                             Batch const& batch,
                             std::span<const float> pairProbability,
                             std::span<const float> noneProbability,
                             double minConfidence,
                             std::vector<Move>& moves) const {
    const std::size_t n = batch.group.size();
    if (pairProbability.size() != n)
      throw cms::Exception("HeldAssignment") << "the model gave " << pairProbability.size() << " pairs, not " << n;
    if (noneProbability.size() != static_cast<std::size_t>(batch.groups))
      throw cms::Exception("HeldAssignment")
          << "the model gave " << noneProbability.size() << " layer clusters, not " << batch.groups;
    for (std::size_t k = 0; k < n;) {
      const auto group = batch.group[k];
      std::size_t best = k;
      for (++k; k < n && batch.group[k] == group; ++k)
        if (pairProbability[k] >= pairProbability[best])
          best = k;
      const float confidence = pairProbability[best];
      if (!(confidence > noneProbability[group]) || !(confidence >= minConfidence))
        continue;
      const int l = held_[first + group];
      // the candidate that holds the layer cluster whole
      int whole = -1;
      if (holderStart_[l + 1] - holderStart_[l] == 1) {
        const auto h = holderOrder_[holderStart_[l]];
        if (std::nearbyint(1000. * std::min(1., static_cast<double>(in_.holderFraction[h]))) == 1000.)
          whole = in_.holderCandidate[h];
      }
      if (batch.candidate[best] != whole)
        moves.push_back({l, batch.candidate[best], confidence});
    }
  }

  void appendCandidateSignature(int trackKey,
                                std::map<unsigned int, float> const& fractions,
                                std::vector<unsigned int>& signature) {
    unsigned int n = 0, sum = 0;
    for (auto const& [layerCluster, fraction] : fractions)
      if (fraction > 0.f) {
        ++n;
        sum += layerCluster;
      }
    signature.insert(signature.end(), {static_cast<unsigned int>(trackKey + 1), n, sum});
  }

  void applyMoves(std::vector<std::map<unsigned int, float>>& fractions,
                  std::span<const int> trackKey,
                  std::span<const int> movedLayerCluster,
                  std::span<const int> destination,
                  std::span<const unsigned int> signature,
                  std::size_t nLayerClusters) {
    if (trackKey.size() != fractions.size())
      throw cms::Exception("HeldAssignment")
          << trackKey.size() << " track keys for " << fractions.size() << " candidates";
    if (movedLayerCluster.size() != destination.size())
      throw cms::Exception("HeldAssignment") << "the lists of moves have different sizes";

    std::vector<unsigned int> kept, keptSignature;
    for (unsigned int c = 0; c < fractions.size(); ++c)
      if (trackKey[c] >= 0 ||
          std::any_of(fractions[c].begin(), fractions[c].end(), [](auto const& lf) { return lf.second > 0.f; })) {
        kept.push_back(c);
        appendCandidateSignature(trackKey[c], fractions[c], keptSignature);
      }
    if (!std::equal(keptSignature.begin(), keptSignature.end(), signature.begin(), signature.end())) {
      const auto [mine, theirs] =
          std::mismatch(keptSignature.begin(), keptSignature.end(), signature.begin(), signature.end());
      throw cms::Exception("HeldAssignment")
          << "the moves were made for another list of candidates: this list has " << kept.size()
          << " candidates, the list of the moves has " << signature.size() / 3
          << "; the first candidate that differs is " << (mine - keptSignature.begin()) / 3
          << ". The module that gives the candidates to HeldAssignmentProducer must have the configuration and the "
             "inputs of this module, without the moves.";
    }

    for (std::size_t i = 0; i < movedLayerCluster.size(); ++i) {
      const int layerCluster = movedLayerCluster[i];
      if (layerCluster < 0 || static_cast<std::size_t>(layerCluster) >= nLayerClusters)
        throw cms::Exception("HeldAssignment")
            << "move " << i << ": the layer cluster " << layerCluster << " is out of range (" << nLayerClusters << ")";
      if (destination[i] < 0 || static_cast<std::size_t>(destination[i]) >= kept.size())
        throw cms::Exception("HeldAssignment") << "move " << i << ": the destination candidate " << destination[i]
                                               << " is out of range (" << kept.size() << ")";
      for (auto& candidateFractions : fractions)
        candidateFractions.erase(layerCluster);
      fractions[kept[destination[i]]][layerCluster] = 1.f;
    }
  }

}  // namespace ticl::heldAssignment
