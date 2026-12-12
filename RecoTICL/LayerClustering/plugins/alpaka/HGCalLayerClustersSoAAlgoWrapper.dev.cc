#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "HGCalLayerClustersSoAAlgoWrapper.h"
#include "ConstantsForClusters.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace cms::alpakatools;
  using namespace hgcal::constants;

  namespace {

    struct TransversePosition {
      float x;
      float y;
    };

    // The transverse position of a scintillator rechit, from its (eta, phi) in (dim1, dim2) and its z
    ALPAKA_FN_ACC ALPAKA_FN_INLINE TransversePosition etaPhiZToXY(const float eta, const float phi, const float z) {
      const float r = z / std::sinh(eta);
      return {r * std::cos(phi), r * std::sin(phi)};
    }

    // The most energetic rechit of a layer cluster is found with one atomicMax on this key. The bits of a non-negative
    // float, read as an integer, are ordered as its value is. For equal energies, ~hit makes the lowest rechit index
    // win. The energy must not be negative.
    ALPAKA_FN_ACC ALPAKA_FN_INLINE uint64_t energyKey(const float energy, const uint32_t hit) {
      return (static_cast<uint64_t>(std::bit_cast<uint32_t>(energy)) << 32) | ~hit;
    }

    ALPAKA_FN_ACC ALPAKA_FN_INLINE uint32_t hitOfEnergyKey(const uint64_t key) { return ~static_cast<uint32_t>(key); }

    // Rechits without a time have a negative time error, and scintillator layer clusters have no time
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool hasTime(const bool isScintillator, const float timeError) {
      return not(isScintillator or timeError <= 0.f);
    }

    // The time of a layer cluster and its error, in ns
    struct LayerClusterTime {
      float time;
      float error;
    };

    // The time of a layer cluster without enough rechits with a time
    constexpr LayerClusterTime kNoTime{-99.f, -1.f};

    // The time of a layer cluster from the n times t of its rechits, with weights w = 1 / timeError^2: the weighted
    // mean of the times in the window of about deltaT holding the most of them, widened by half its width on each
    // side. Same algorithm and floating point operations as ComputeClusterTime::fixSizeHighestDensity with its
    // default parameters. t and w are sorted in place, by time.
    ALPAKA_FN_ACC ALPAKA_FN_INLINE LayerClusterTime fixSizeHighestDensity(float* t,
                                                                          float* w,
                                                                          const uint32_t n,
                                                                          const uint32_t minNHits) {
      constexpr float deltaT = 0.210f;  // width of the window, in ns
      constexpr float timeWidthBy = 0.5f;
      if (n < minNHits or n == 0) {
        return kNoTime;
      }

      // insertion sort by increasing time: the fastest for so few elements (a CE-E layer cluster has 3.4 rechits on
      // average)
      for (uint32_t i = 1; i < n; ++i) {
        const float ti = t[i];
        const float wi = w[i];
        uint32_t j = i;
        for (; j > 0 and t[j - 1] > ti; --j) {
          t[j] = t[j - 1];
          w[j] = w[j - 1];
        }
        t[j] = ti;
        w[j] = wi;
      }

      // The window [start, last] starting at each time t[start] holds the times up to t[start] + deltaT + tolerance.
      // Keep the one with the most times; when its width is within tolerance of deltaT, the tolerance shrinks to
      // that difference. As t is sorted, last only moves forward with start, unless the tolerance has just shrunk.
      uint32_t maxElements = 0;
      uint32_t startEl = 0;
      uint32_t endEl = 0;
      float timeW = 0.f;
      float tolerance = 0.05f;
      uint32_t last = 0;
      for (uint32_t start = 0; start < n; ++start) {
        last = std::max(last, start);
        while (last > start and t[last] - t[start] > deltaT + tolerance) {
          --last;
        }
        while (last + 1 < n and t[last + 1] - t[start] <= deltaT + tolerance) {
          ++last;
        }
        if (last - start + 1 > maxElements) {
          maxElements = last - start + 1;
          const float width = t[last] - t[start];
          if (std::abs(deltaT - width) < tolerance) {
            tolerance = std::abs(deltaT - width);
          }
          startEl = start;
          endEl = last;
          timeW = width;
        }
      }

      // the weighted mean of the times within half of the window width around it
      const float halfTimeDiff = timeW * timeWidthBy;
      float sum = 0.f;
      float num = 0.f;
      for (uint32_t ij = 0; ij <= startEl; ++ij) {
        if (t[ij] > t[startEl] - halfTimeDiff) {
          for (uint32_t kl = ij; kl < n and t[kl] < t[endEl] + halfTimeDiff; ++kl) {
            sum += t[kl] * w[kl];
            num += w[kl];
          }
          break;
        }
      }
      if (num == 0.f) {
        return kNoTime;
      }
      // the error is computed in double precision, like in ComputeClusterTime
      return {sum / num, static_cast<float>(1. / std::sqrt(static_cast<double>(num)))};
    }

    // Per rechit -> per layer cluster: the number of rechits, the DetId of the seed and the key of the most energetic
    // rechit. Integer atomics only, so the results do not depend on the order of the threads.
    struct KernelCountHits {
      ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                    HGCalSoARecHitsDeviceCollection::ConstView recHits,
                                    HGCalSoARecHitsExtraDeviceCollection::ConstView recHitsClustering,
                                    reco::CaloClusterDeviceCollection::View layerClusters,
                                    uint32_t* hitCounts,
                                    uint64_t* maxEnergyKey) const {
        for (auto i : uniform_elements(acc, recHits.metadata().size())) {
          const int c = recHitsClustering[i].clusterIndex();
          if (c == kInvalidCluster) {
            continue;
          }
          alpaka::atomicAdd(acc, &hitCounts[c], 1u);
          alpaka::atomicMax(acc, &maxEnergyKey[c], energyKey(recHits[i].energy(), i));
          if (recHitsClustering[i].isSeed() == 1) {
            layerClusters.indexes()[c].seedID() = recHits[i].detid();
          }
        }
      }
    };

    // Per rechit: its index in the segment of its layer cluster in hits, which starts at hitOffsets[c]. The order in a
    // segment depends on the order of the threads; KernelSortHits sorts it.
    struct KernelFillHits {
      ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                    uint32_t nRecHits,
                                    HGCalSoARecHitsExtraDeviceCollection::ConstView recHitsClustering,
                                    const uint32_t* hitOffsets,
                                    uint32_t* hitFilled,
                                    uint32_t* hits) const {
        for (auto i : uniform_elements(acc, nRecHits)) {
          const int c = recHitsClustering[i].clusterIndex();
          if (c == kInvalidCluster) {
            continue;
          }
          hits[hitOffsets[c] + alpaka::atomicAdd(acc, &hitFilled[c], 1u)] = i;
        }
      }
    };

    // Per rechit: its index in sortedHits, so that the segment of each layer cluster is in increasing rechit order. The
    // rank of a rechit is the number of rechits of its layer cluster with a smaller index.
    struct KernelSortHits {
      ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                    uint32_t nRecHits,
                                    HGCalSoARecHitsExtraDeviceCollection::ConstView recHitsClustering,
                                    const uint32_t* hitOffsets,
                                    const uint32_t* hits,
                                    uint32_t* sortedHits) const {
        for (auto i : uniform_elements(acc, nRecHits)) {
          const int c = recHitsClustering[i].clusterIndex();
          if (c == kInvalidCluster) {
            continue;
          }
          const uint32_t first = hitOffsets[c];
          const uint32_t last = hitOffsets[c + 1];
          uint32_t rank = 0;
          for (uint32_t k = first; k < last; ++k) {
            rank += hits[k] < i;
          }
          sortedHits[first + rank] = i;
        }
      }
    };

    // Per layer cluster, from its rechits in increasing index order, so that the floating point sums are the same in
    // every run: the energy, the number of cells, the transverse position, z, the layer and the time. The transverse
    // position is the weighted mean of the scintillator rechits, weighted by their energy, or of the silicon rechits
    // within 1.3 cm (1+6 cells, for all thicknesses) of the most energetic one, weighted by max(thresholdW0 +
    // log(energy / cluster energy), 0). Without a weight, it is the one of the most energetic rechit. Also sets the
    // columns not computed here to the defaults of reco::CaloCluster.
    struct KernelLayerClusters {
      ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                    ::reco::CaloCluster::AlgoId algoId,
                                    float thresholdW0,
                                    float positionDeltaRho2,
                                    bool isScintillator,
                                    uint32_t nHitsTime,
                                    HGCalSoARecHitsDeviceCollection::ConstView recHits,
                                    reco::CaloClusterDeviceCollection::View layerClusters,
                                    const uint64_t* maxEnergyKey,
                                    const uint32_t* hitOffsets,
                                    const uint32_t* hits,
                                    float* times,
                                    float* weights) const {
        for (auto c : uniform_elements(acc, layerClusters.position().metadata().size())) {
          const uint32_t first = hitOffsets[c];
          const uint32_t n = hitOffsets[c + 1] - first;
          const uint32_t* segment = hits + first;
          layerClusters.energy()[c].correctedEnergy() = -1.f;
          layerClusters.energy()[c].correctedEnergyUncertainty() = -1.f;
          layerClusters.indexes()[c].algoID() = algoId;
          layerClusters.indexes()[c].flags() = 0;
          if (n == 0) {
            // a layer cluster without rechits has no seed, no position and no time
            layerClusters.indexes()[c].seedID() = 0;
            layerClusters.energy()[c].energy() = 0.f;
            auto position = layerClusters.position()[c];
            position.x() = 0.f;
            position.y() = 0.f;
            position.z() = 0.f;
            position.layer() = 0;
            position.cells() = 0;
            layerClusters.timing()[c].time() = kNoTime.time;
            layerClusters.timing()[c].timeError() = kNoTime.error;
            continue;
          }

          float energy = 0.f;
          for (uint32_t k = 0; k < n; ++k) {
            energy += recHits[segment[k]].energy();
          }

          const uint32_t maxHit = hitOfEnergyKey(maxEnergyKey[c]);
          float x = 0.f;
          float y = 0.f;
          float weightSum = 0.f;
          // the number of rechits with a time; their times and time weights fill the start of the segment of the layer
          // cluster in times and weights
          uint32_t nTimes = 0;
          for (uint32_t k = 0; k < n; ++k) {
            const uint32_t i = segment[k];
            // every rechit with a time takes part in the time, also the ones outside of the position window below
            const float timeError = recHits[i].timeError();
            if (hasTime(isScintillator, timeError)) {
              times[first + nTimes] = recHits[i].time();
              weights[first + nTimes] = 1.f / (timeError * timeError);
              ++nTimes;
            }

            if (isScintillator) {
              const float hitEnergy = recHits[i].energy();
              const TransversePosition xy = etaPhiZToXY(recHits[i].dim1(), recHits[i].dim2(), recHits[i].dim3());
              x += xy.x * hitEnergy;
              y += xy.y * hitEnergy;
              weightSum += hitEnergy;
              continue;
            }

            const float d1 = recHits[i].dim1() - recHits[maxHit].dim1();
            const float d2 = recHits[i].dim2() - recHits[maxHit].dim2();
            if (std::fmaf(d1, d1, d2 * d2) > positionDeltaRho2) {
              continue;
            }
            const float weight = std::max(thresholdW0 + std::log(recHits[i].energy() / energy), 0.f);
            x += recHits[i].dim1() * weight;
            y += recHits[i].dim2() * weight;
            weightSum += weight;
          }

          auto position = layerClusters.position()[c];
          if (weightSum > 0.f) {
            const float invWeightSum = 1.f / weightSum;
            position.x() = x * invWeightSum;
            position.y() = y * invWeightSum;
          } else if (isScintillator) {
            const TransversePosition xy =
                etaPhiZToXY(recHits[maxHit].dim1(), recHits[maxHit].dim2(), recHits[maxHit].dim3());
            position.x() = xy.x;
            position.y() = xy.y;
          } else {
            position.x() = recHits[maxHit].dim1();
            position.y() = recHits[maxHit].dim2();
          }
          position.z() = recHits[maxHit].dim3();
          position.layer() = recHits[maxHit].layer();
          position.cells() = static_cast<int>(n);
          layerClusters.energy()[c].energy() = energy;

          const LayerClusterTime time = fixSizeHighestDensity(times + first, weights + first, nTimes, nHitsTime);
          layerClusters.timing()[c].time() = time.time;
          layerClusters.timing()[c].timeError() = time.error;
        }
      }
    };

  }  // namespace

  void HGCalLayerClustersSoAAlgoWrapper::run(Queue& queue,
                                             uint32_t nLayerClusters,
                                             ::reco::CaloCluster::AlgoId algoId,
                                             float thresholdW0,
                                             float positionDeltaRho2,
                                             bool isScintillator,
                                             uint32_t nHitsTime,
                                             HGCalSoARecHitsDeviceCollection::ConstView recHits,
                                             HGCalSoARecHitsExtraDeviceCollection::ConstView recHitsClustering,
                                             reco::CaloClusterDeviceCollection::View layerClusters) const {
    if (nLayerClusters == 0) {
      return;
    }
    const uint32_t nRecHits = recHits.metadata().size();

    // Per layer cluster: the number of rechits, and the key of the most energetic rechit (0 is below any rechit).
    // The rechits of layer cluster c are at [hitOffsets[c], hitOffsets[c + 1]) in hits, in the order of the threads,
    // and in sortedHits, in increasing index order. The times and time weights of the ones with a time are at the start
    // of the same range in times and weights.
    auto hitCounts = make_device_buffer<uint32_t[]>(queue, nLayerClusters);
    alpaka::memset(queue, hitCounts, 0x0);
    auto maxEnergyKey = make_device_buffer<uint64_t[]>(queue, nLayerClusters);
    alpaka::memset(queue, maxEnergyKey, 0x0);
    auto hitOffsets = make_device_buffer<uint32_t[]>(queue, nLayerClusters + 1);
    alpaka::memset(queue, hitOffsets, 0x0);
    auto hitFilled = make_device_buffer<uint32_t[]>(queue, nLayerClusters);
    alpaka::memset(queue, hitFilled, 0x0);
    auto hits = make_device_buffer<uint32_t[]>(queue, nRecHits);
    auto sortedHits = make_device_buffer<uint32_t[]>(queue, nRecHits);
    auto times = make_device_buffer<float[]>(queue, nRecHits);
    auto weights = make_device_buffer<float[]>(queue, nRecHits);

    constexpr uint32_t blockSize = 64;
    const auto workDivRecHits = make_workdiv<Acc1D>(divide_up_by(nRecHits, blockSize), blockSize);
    const auto workDivLayerClusters = make_workdiv<Acc1D>(divide_up_by(nLayerClusters, blockSize), blockSize);
    alpaka::exec<Acc1D>(queue,
                        workDivRecHits,
                        KernelCountHits{},
                        recHits,
                        recHitsClustering,
                        layerClusters,
                        hitCounts.data(),
                        maxEnergyKey.data());
    // inclusive scan of the counts, so hitOffsets[c + 1] is where the segment of layer cluster c ends
    iterativePrefixScan<Acc1D>(queue, hitCounts.data(), hitOffsets.data() + 1, nLayerClusters);
    alpaka::exec<Acc1D>(queue,
                        workDivRecHits,
                        KernelFillHits{},
                        nRecHits,
                        recHitsClustering,
                        hitOffsets.data(),
                        hitFilled.data(),
                        hits.data());
    alpaka::exec<Acc1D>(queue,
                        workDivRecHits,
                        KernelSortHits{},
                        nRecHits,
                        recHitsClustering,
                        hitOffsets.data(),
                        hits.data(),
                        sortedHits.data());
    alpaka::exec<Acc1D>(queue,
                        workDivLayerClusters,
                        KernelLayerClusters{},
                        algoId,
                        thresholdW0,
                        positionDeltaRho2,
                        isScintillator,
                        nHitsTime,
                        recHits,
                        layerClusters,
                        maxEnergyKey.data(),
                        hitOffsets.data(),
                        sortedHits.data(),
                        times.data(),
                        weights.data());
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE
