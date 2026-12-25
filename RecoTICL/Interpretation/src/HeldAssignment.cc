#include "RecoTICL/Interpretation/interface/HeldAssignment.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "DataFormats/Math/interface/libminifloat.h"
#include "FWCore/Utilities/interface/Exception.h"

namespace {
  constexpr double kReach = 15.;  // largest distance of a layer cluster from the axis of a candidate, cm
  constexpr double kMinPt = 0.5;  // smallest pT of a candidate that takes layer clusters, GeV
  constexpr double kRadius = 8.;  // radius of the neighbourhood of a layer cluster in (x, y, z / 2), cm
  constexpr double kZScale = 0.5;
  constexpr double kSpeedOfLight = 29.9792458;  // cm/ns
  constexpr double kMinTimeError = 0.02;        // ns
  constexpr std::array<double, 3> kDepthQuantiles{{0.1, 0.5, 0.9}};

  double squared(double v) { return v * v; }

  // Cells of a fixed width from low; a value outside belongs to the first or to the last cell.
  struct Axis {
    double low, width;
    int cells;
    int cell(double v) const { return static_cast<int>(std::clamp((v - low) / width, 0., cells - 1.)); }
  };
  // Transverse plane and |z| of HGCAL for the candidate axes; transverse plane and z / 2 for the neighbours.
  constexpr Axis kAxisXY{-300., 10., 60};
  constexpr Axis kAxisZ{300., 10., 23};
  constexpr Axis kNeighbourXY{-300., kRadius, 75};
  constexpr Axis kNeighbourZ{-272., kRadius, 68};

  std::size_t axisCell(bool positive, int slab, int ix, int iy) {
    return ((positive * kAxisZ.cells + slab) * static_cast<std::size_t>(kAxisXY.cells) + ix) * kAxisXY.cells + iy;
  }
  constexpr std::size_t kAxisCells = 2ul * kAxisZ.cells * kAxisXY.cells * kAxisXY.cells;

  std::size_t neighbourCell(int ix, int iy, int iz) {
    return (static_cast<std::size_t>(ix) * kNeighbourXY.cells + iy) * kNeighbourZ.cells + iz;
  }
  constexpr std::size_t kNeighbourCells = 1ul * kNeighbourXY.cells * kNeighbourXY.cells * kNeighbourZ.cells;
}  // namespace

namespace ticl::heldAssignment {

  float reducedPrecision(double value) {
    return MiniFloatConverter::reduceMantissaToNbits<14>(static_cast<float>(value));
  }

  Features::Features(Inputs const& in) : in_(in) {
    const auto nLayerClusters = in.layerClusters.size();
    layerClusters_.resize(nLayerClusters);
    for (std::size_t l = 0; l < nLayerClusters; ++l) {
      auto const& lc = in.layerClusters[l];
      auto& state = layerClusters_[l];
      const double x = lc.x, y = lc.y, z = lc.z;
      if (lc.timeError > 0.f) {
        state.time = lc.time - std::sqrt(x * x + y * y + z * z) / kSpeedOfLight;
        state.timeInverseVariance = 1. / squared(std::max<double>(lc.timeError, kMinTimeError));
      }
      if (std::isfinite(z))
        state.depthBin = static_cast<int>(std::clamp((std::abs(z) - 320.) / 6., 0., kDepthBins - 1.));
    }

    shareStart_.assign(nLayerClusters + 1, 0);
    for (auto const& h : in.holders) {
      if (static_cast<std::size_t>(h.candidate) >= in.candidates.size() ||
          static_cast<std::size_t>(h.layerCluster) >= nLayerClusters)
        throw cms::Exception("HeldAssignment")
            << "candidate " << h.candidate << " holds the layer cluster " << h.layerCluster << ": out of range";
      ++shareStart_[h.layerCluster + 1];
    }
    for (std::size_t l = 0; l < nLayerClusters; ++l) {
      auto const& lc = in.layerClusters[l];
      if (shareStart_[l + 1] > 0 && std::isfinite(lc.x) && std::isfinite(lc.y) && std::isfinite(lc.z))
        held_.push_back(static_cast<int>(l));
      shareStart_[l + 1] += shareStart_[l];
    }
    shares_.resize(in.holders.size());
    auto next = shareStart_;
    for (auto const& h : in.holders)
      shares_[next[h.layerCluster]++] = {
          h.candidate, h.fraction, static_cast<double>(h.fraction) * in.layerClusters[h.layerCluster].energy};

    tracksters_.resize(in.tracksters.size());
    for (auto const& h : in.holders) {
      const int t = in.layerClusters[h.layerCluster].trackster;
      if (t < 0)
        continue;
      auto& sharing = tracksters_[t].candidates;
      // the holders are in increasing order of candidate
      if (sharing.empty() || sharing.back().first != h.candidate)
        sharing.emplace_back(h.candidate, 0.);
      sharing.back().second += static_cast<double>(h.fraction) * in.layerClusters[h.layerCluster].energy;
    }
    for (const int l : held_)
      if (const int t = in.layerClusters[l].trackster; t >= 0)
        tracksters_[t].heldEnergy += in.layerClusters[l].energy;

    std::vector<std::vector<int>> endcaps(2);
    fillCandidates(endcaps);
    fillDepths();
    fillAxisGrid(endcaps);
    fillNeighbourGrid();
  }

  // The sums over the layer clusters of each candidate, its axis, and the logarithms of its features. endcaps gets the
  // candidates that take layer clusters, in the negative and in the positive endcap.
  void Features::fillCandidates(std::vector<std::vector<int>>& endcaps) {
    const auto n = in_.candidates.size();
    candidates_.resize(n);
    std::vector<std::array<double, 3>> sums(n);
    for (auto const& h : in_.holders) {
      auto const& lc = in_.layerClusters[h.layerCluster];
      auto const& state = layerClusters_[h.layerCluster];
      auto& c = candidates_[h.candidate];
      const double f = h.fraction, w = f * lc.energy;
      c.energy += w;
      sums[h.candidate][0] += w * lc.x;
      sums[h.candidate][1] += w * lc.y;
      sums[h.candidate][2] += w * lc.z;
      c.hadEnergy += w * lc.hadronic;
      c.timeWeight += f * state.timeInverseVariance;
      c.timeSum += f * (state.timeInverseVariance * state.time);
      c.depthEnergy[state.depthBin] += w;
      ++c.holders;
    }
    for (std::size_t i = 0; i < n; ++i) {
      auto const& candidate = in_.candidates[i];
      auto& c = candidates_[i];
      const double norm = std::max(c.energy, 1e-9);
      const double bx = sums[i][0] / norm, by = sums[i][1] / norm, bz = sums[i][2] / norm;
      c.barycentreZ = c.energy > 0. ? bz : 0.;
      // The axis is the track at the HGCAL front, or for a neutral candidate the line from the origin through the
      // barycentre of its layer clusters.
      double side = 0.;
      if (candidate.hasImpact) {
        const double dx = candidate.trackDxDz, dy = candidate.trackDyDz, z = candidate.trackZ;
        c.axis = {{dx, dy, candidate.trackX - dx * z, candidate.trackY - dy * z}};
        side = z;
      } else if (!candidate.hasTrack && c.energy > 0. && std::abs(bz) > 1.) {
        c.axis = {{bx / bz, by / bz, 0., 0.}};
        side = bz;
      }
      if (side != 0. && candidate.pt >= kMinPt)
        endcaps[side > 0.].push_back(static_cast<int>(i));
      c.momentum = candidate.hasImpact ? candidate.trackP : std::max(candidate.energy, 1e-3f);
      c.trackMomentum = candidate.hasImpact ? candidate.trackP : 0.f;
      c.momentumError = (candidate.hasImpact ? candidate.trackPError : 0.f) / std::max(c.momentum, 1e-3f);
      c.logMomentum = std::log(std::max(c.momentum, 1e-3f));
      c.logTrackMomentum = std::log(std::max(c.trackMomentum, 1e-2f));
      c.logEnergy = std::log(std::max(c.energy, 1e-3));
      c.logHolders = std::log(c.holders + 1.);
      c.energyOverMomentum = std::min(c.energy / static_cast<double>(std::max(c.momentum, 1e-3f)), 10.);
      c.hadFraction = c.hadEnergy / std::max(c.energy, 1e-6);
    }
    for (auto const& h : in_.holders) {
      auto const& lc = in_.layerClusters[h.layerCluster];
      auto& c = candidates_[h.candidate];
      auto const& a = c.axis;
      c.spread += static_cast<double>(h.fraction) * lc.energy *
                  (squared(a[0] * lc.z + a[2] - lc.x) + squared(a[1] * lc.z + a[3] - lc.y));
    }
  }

  // |z| where the cumulative energy of the layer clusters of each candidate reaches 10, 50 and 90%. A candidate without
  // layer clusters gets the largest |z| of the previous candidate that has layer clusters, or the smallest |z| of the
  // first one when there is no previous one: the network is trained with these values.
  void Features::fillDepths() {
    std::vector<std::pair<double, double>> profile;  // |z|, energy
    double depthOfEmpty = 0.;
    std::size_t firstWithLayerClusters = in_.candidates.size();
    auto h = in_.holders.begin();
    for (std::size_t i = 0; i < in_.candidates.size(); ++i) {
      auto& c = candidates_[i];
      profile.clear();
      for (; h != in_.holders.end() && static_cast<std::size_t>(h->candidate) == i; ++h) {
        auto const& lc = in_.layerClusters[h->layerCluster];
        profile.emplace_back(std::abs(lc.z), static_cast<double>(h->fraction) * lc.energy);
      }
      if (profile.empty()) {
        c.depth.fill(depthOfEmpty);
        continue;
      }
      std::sort(profile.begin(), profile.end());
      double sum = 0.;
      std::size_t k = 0;
      for (std::size_t q = 0; q < kDepthQuantiles.size(); ++q) {
        const double target = kDepthQuantiles[q] * c.energy * (1. - 1e-9);
        while (k + 1 < profile.size() && sum + profile[k].second < target)
          sum += profile[k++].second;
        c.depth[q] = profile[k].first;
      }
      if (firstWithLayerClusters == in_.candidates.size()) {
        firstWithLayerClusters = i;
        for (std::size_t j = 0; j < i; ++j)
          candidates_[j].depth.fill(profile.front().first);
      }
      depthOfEmpty = profile.back().first;
    }
  }

  // Each cell holds the candidates of its endcap, in increasing order, whose axis comes within kReach in x and in y of
  // a point of the cell.
  void Features::fillAxisGrid(std::vector<std::vector<int>> const& endcaps) {
    auto forEachCell = [&](auto&& f) {
      for (const bool positive : {false, true})
        for (const int i : endcaps[positive]) {
          auto const& a = candidates_[i].axis;
          for (int slab = 0; slab < kAxisZ.cells; ++slab) {
            const double z0 = (positive ? 1. : -1.) * (kAxisZ.low + slab * kAxisZ.width);
            const double z1 = z0 + (positive ? 1. : -1.) * kAxisZ.width;
            const auto [xLow, xHigh] = std::minmax({a[0] * z0 + a[2], a[0] * z1 + a[2]});
            const auto [yLow, yHigh] = std::minmax({a[1] * z0 + a[3], a[1] * z1 + a[3]});
            for (int ix = kAxisXY.cell(xLow - kReach); ix <= kAxisXY.cell(xHigh + kReach); ++ix)
              for (int iy = kAxisXY.cell(yLow - kReach); iy <= kAxisXY.cell(yHigh + kReach); ++iy)
                f(axisCell(positive, slab, ix, iy), i);
          }
        }
    };
    axisStart_.assign(kAxisCells + 1, 0);
    forEachCell([&](std::size_t cell, int) { ++axisStart_[cell + 1]; });
    std::partial_sum(axisStart_.begin(), axisStart_.end(), axisStart_.begin());
    axisCandidates_.resize(axisStart_.back());
    auto next = axisStart_;
    forEachCell([&](std::size_t cell, int i) { axisCandidates_[next[cell]++] = i; });
  }

  void Features::fillNeighbourGrid() {
    auto cellOf = [&](int l) {
      auto const& lc = in_.layerClusters[l];
      return neighbourCell(kNeighbourXY.cell(lc.x), kNeighbourXY.cell(lc.y), kNeighbourZ.cell(kZScale * lc.z));
    };
    neighbourStart_.assign(kNeighbourCells + 1, 0);
    for (const int l : held_)
      ++neighbourStart_[cellOf(l) + 1];
    std::partial_sum(neighbourStart_.begin(), neighbourStart_.end(), neighbourStart_.begin());
    neighbours_.resize(held_.size());
    auto next = neighbourStart_;
    for (const int l : held_) {
      auto const& lc = in_.layerClusters[l];
      neighbours_[next[cellOf(l)]++] = {lc.x, lc.y, kZScale * lc.z, lc.energy, l};
    }
  }

  int Features::wholeHolder(int layerCluster) const {
    const auto shares = sharesOf(layerCluster);
    return shares.size() == 1 && shares[0].fraction > 0.9995f ? shares[0].candidate : -1;
  }

  double Features::energyOverTrackMomentum(CandidateState const& c, double added) const {
    return c.trackMomentum > 0.f
               ? std::min((c.energy + added) / static_cast<double>(std::max(c.trackMomentum, 1e-3f)), 10.)
               : -1.;
  }

  std::size_t Features::fill(std::size_t first, std::size_t maxPairs, Batch& batch) const {
    batch.layerCluster.clear();
    batch.group.clear();
    batch.candidate.clear();
    batch.features.clear();
    std::vector<std::pair<double, int>> near;  // distance from the axis, candidate
    // The neighbours of the layer cluster in each candidate: energy, energy weighted by 1 / (distance + 0.5 cm)^2, and
    // the smallest distance of a neighbour of which the candidate holds more than 30%.
    struct Neighbourhood {
      double energy = 0., density = 0., distance = kRadius;
      bool touched = false;
    };
    std::vector<Neighbourhood> around(candidates_.size());
    std::vector<int> touched;
    std::vector<double> held, own, share;
    std::vector<uint32_t> order, densityRank;

    std::size_t end = first;
    for (; end < held_.size(); ++end) {
      const int l = held_[end];
      auto const& lc = in_.layerClusters[l];
      auto const& state = layerClusters_[l];
      const double e = lc.energy, x = lc.x, y = lc.y, z = lc.z;

      // Candidates of the same endcap with the axis within kReach, nearest first.
      near.clear();
      if (std::abs(z) >= kAxisZ.low && std::abs(z) < kAxisZ.low + kAxisZ.cells * kAxisZ.width) {
        const auto cell = axisCell(z > 0., kAxisZ.cell(std::abs(z)), kAxisXY.cell(x), kAxisXY.cell(y));
        for (auto k = axisStart_[cell]; k < axisStart_[cell + 1]; ++k) {
          const int c = axisCandidates_[k];
          auto const& a = candidates_[c].axis;
          const double dx = a[0] * z + a[2] - x, dy = a[1] * z + a[3] - y;
          if (dx * dx + dy * dy < kReach * kReach)
            near.emplace_back(std::hypot(dx, dy), c);
        }
      }
      if (near.empty() || (near.size() == 1 && near[0].second == wholeHolder(l)))
        continue;
      const std::size_t n = near.size();
      if (!batch.group.empty() && batch.group.size() + n > maxPairs)
        break;
      std::sort(near.begin(), near.end());

      double neighbourEnergy = 0., neighbourDensity = 0.;
      const double scaledZ = kZScale * z;
      const int ix = kNeighbourXY.cell(x), iy = kNeighbourXY.cell(y), iz = kNeighbourZ.cell(scaledZ);
      for (int jx = std::max(ix - 1, 0); jx <= std::min(ix + 1, kNeighbourXY.cells - 1); ++jx)
        for (int jy = std::max(iy - 1, 0); jy <= std::min(iy + 1, kNeighbourXY.cells - 1); ++jy) {
          const auto kEnd = neighbourStart_[neighbourCell(jx, jy, std::min(iz + 1, kNeighbourZ.cells - 1)) + 1];
          for (auto k = neighbourStart_[neighbourCell(jx, jy, std::max(iz - 1, 0))]; k < kEnd; ++k) {
            auto const& neighbour = neighbours_[k];
            const double d2 =
                squared(x - neighbour.x) + squared(y - neighbour.y) + squared(scaledZ - neighbour.scaledZ);
            if (d2 > kRadius * kRadius || neighbour.layerCluster == l)
              continue;
            const double d = std::sqrt(d2), weight = 1. / squared(d + .5);
            neighbourEnergy += neighbour.energy;
            neighbourDensity += neighbour.energy * weight;
            for (auto const& s : sharesOf(neighbour.layerCluster)) {
              auto& a = around[s.candidate];
              if (!a.touched) {
                a.touched = true;
                touched.push_back(s.candidate);
              }
              a.energy += s.energy;
              a.density += s.energy * weight;
              if (s.fraction > .3f)
                a.distance = std::min(a.distance, d);
            }
          }
        }

      held.assign(n, 0.);
      own.resize(n);
      share.resize(n);
      order.resize(n);
      densityRank.resize(n);
      double trackMomentumSum = 0.;
      for (std::size_t k = 0; k < n; ++k) {
        const int c = near[k].second;
        for (auto const& s : sharesOf(l))
          if (s.candidate == c)
            held[k] = s.fraction;
        own[k] = held[k] * e;
        share[k] = around[c].density / std::max(neighbourDensity, 1e-9);
        trackMomentumSum += in_.candidates[c].hasTrack ? candidates_[c].momentum : 0.f;
        order[k] = k;
      }
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const double da = around[near[a].second].density, db = around[near[b].second].density;
        return da != db ? da > db : a < b;
      });
      for (std::size_t r = 0; r < n; ++r)
        densityRank[order[r]] = r;

      const bool has = lc.trackster >= 0;
      const FinalTrackster ts = has ? in_.tracksters[lc.trackster] : FinalTrackster{.x = lc.x, .y = lc.y, .z = lc.z};
      auto const* sharing = has ? &tracksters_[lc.trackster] : nullptr;
      const double raw = has ? std::max(static_cast<double>(ts.rawEnergy), 1e-3) : 1.;
      const double logEnergy = std::log(std::max(e, 1e-3));
      const double logRaw = has ? std::log(raw) : logEnergy;
      const double logCells = std::log(static_cast<double>(std::max(lc.cells, 1)));
      const double radius = std::hypot(x, y);
      const bool hasTime = state.timeInverseVariance > 0.;
      const int bin = state.depthBin;

      const auto group = static_cast<int64_t>(batch.layerCluster.size());
      batch.layerCluster.push_back(l);
      batch.group.insert(batch.group.end(), n, group);
      const auto firstRow = batch.features.size();
      batch.features.resize(firstRow + n * kFeatures);
      float* out = batch.features.data() + firstRow;
      for (std::size_t k = 0; k < n; ++k) {
        const auto [d, i] = near[k];
        auto const& candidate = in_.candidates[i];
        auto const& c = candidates_[i];
        auto const& a = c.axis;
        double shareOfTrackster = 0.;
        if (has)
          for (auto const& [j, energy] : sharing->candidates)
            if (j == i)
              shareOfTrackster = energy / std::max(sharing->heldEnergy, 1e-9);
        const double absBz = std::abs(c.barycentreZ);
        const double rest = std::max(c.energy - own[k], 0.);
        // time of the layer cluster against the mean time of the rest of the candidate
        const double ownWeight = own[k] / std::max(e, 1e-9) * state.timeInverseVariance;
        const double restWeight = std::max(c.timeWeight - ownWeight, 0.);
        const bool bothTimes = hasTime && restWeight > 1.;
        const double timeDifference =
            bothTimes ? state.time - (c.timeSum - ownWeight * state.time) / std::max(restWeight, 1e-9) : 0.;
        const double energyAtDepth = c.depthEnergy[bin] + (bin > 0 ? c.depthEnergy[bin - 1] : 0.) +
                                     (bin < kDepthBins - 1 ? c.depthEnergy[bin + 1] : 0.) - own[k];
        const double rms = std::sqrt(std::max(c.spread - own[k] * (d * d), 0.) / std::max(rest, 1e-6));
        // rival: the nearest candidate; for the nearest candidate, the second one
        const bool hasRival = n > 1;
        const std::size_t rival = k == 0 && hasRival ? 1 : 0;
        auto const& r = candidates_[near[rival].second];
        const int pdgId = std::abs(candidate.pdgId);

        const std::array<double, kFeatures> row{{
            logEnergy,
            std::abs(z),
            radius,
            logCells,
            static_cast<double>(lc.silicon),
            static_cast<double>(lc.hadronic),
            static_cast<double>(lc.usable),
            logRaw,
            ts.rawEmEnergy / raw,
            ts.emProbability,
            ts.hadProbability,
            has ? static_cast<double>(sharing->candidates.size()) : 0.,
            e / (has ? raw : std::max(e, 1e-3)),
            d,
            a[0] * z + a[2] - x,
            a[1] * z + a[3] - y,
            candidate.hasTrack ? 1. : 0.,
            c.logMomentum,
            c.momentumError,
            c.logEnergy,
            c.energyOverMomentum,
            held[k] > 0. ? 1. : 0.,
            shareOfTrackster > 0. ? 1. : 0.,
            held[k],
            std::min(std::hypot(a[0] * ts.z + a[2] - ts.x, a[1] * ts.z + a[3] - ts.y), 100.),
            std::abs(z) - absBz,
            static_cast<double>(k),
            static_cast<double>(n),
            trackMomentumSum,
            hasRival ? near[rival].first : kReach,
            pdgId == 11 || pdgId == 22 ? 1. : 0.,
            absBz,
            // neighbours
            around[i].distance,
            std::log(around[i].energy + 1e-2),
            around[i].energy / std::max(neighbourEnergy, 1e-6),
            std::min(static_cast<double>(densityRank[k]), 20.),
            share[k],
            // time
            hasTime ? 1. : 0.,
            bothTimes ? 1. : 0.,
            std::clamp(timeDifference, -1., 1.),
            bothTimes ? std::clamp(timeDifference / std::sqrt(squared(std::max<double>(lc.timeError, kMinTimeError)) +
                                                              1. / std::max(restWeight, 1e-9)),
                                   -20.,
                                   20.)
                      : 0.,
            // depth and width of the candidate
            c.depth[0],
            c.depth[1],
            c.depth[2],
            std::abs(z) - c.depth[0],
            std::log(std::max(energyAtDepth, 0.) + 1e-2),
            std::min(rms, 30.),
            std::min(d / (rms + .5), 20.),
            c.logHolders,
            c.hadFraction,
            // the candidate and its rival
            shareOfTrackster,
            hasRival ? r.logTrackMomentum : -5.f,
            hasRival ? energyOverTrackMomentum(r, 0.) : -2.,
            hasRival && r.trackMomentum > 0.f ? 1. : 0.,
            energyOverTrackMomentum(c, e - own[k]),
            hasRival ? energyOverTrackMomentum(r, e - own[rival]) : -2.,
            hasRival ? near[rival].first : 2. * kReach,
            hasRival ? share[rival] : 0.,
        }};
        batch.candidate.push_back(i);
        out = std::transform(row.begin(), row.end(), out, [](double v) { return static_cast<float>(v); });
      }

      for (const int c : touched)
        around[c] = {};
      touched.clear();
    }
    return end;
  }

  void Features::selectMoves(Batch const& batch,
                             std::span<const float> pairProbability,
                             std::span<const float> noneProbability,
                             double minConfidence,
                             std::vector<Move>& moves) const {
    const std::size_t n = batch.group.size();
    if (pairProbability.size() != n || noneProbability.size() != batch.layerCluster.size())
      throw cms::Exception("HeldAssignment")
          << "the model gave " << pairProbability.size() << " pairs and " << noneProbability.size()
          << " layer clusters, not " << n << " and " << batch.layerCluster.size();
    for (std::size_t k = 0; k < n;) {
      const auto group = batch.group[k];
      std::size_t best = k;
      for (++k; k < n && batch.group[k] == group; ++k)
        if (pairProbability[k] >= pairProbability[best])
          best = k;
      const float confidence = pairProbability[best];
      const int l = batch.layerCluster[group];
      if (confidence > noneProbability[group] && confidence >= minConfidence && batch.candidate[best] != wholeHolder(l))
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
