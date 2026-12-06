// The only file of the library that includes alpaka: the serial host backend of the alpaka-serial tool.
#include "RecoTICL/Linking/plugins/CLUEstering2D.h"

#include <algorithm>
#include <cmath>
#include <span>

#include "CLUEstering/CLUEstering.hpp"

namespace ticl {

  struct CLUEstering2D::Impl {
    Impl(float dc, float rhoc, float dm, bool periodic)
        : queue(alpaka::getDevByIdx(clue::Platform{}, 0u)), clusterer(dc, rhoc, dm, dm), periodicY(periodic) {
      if (periodicY)
        clusterer.setWrappedCoordinates(0, 1);
    }
    clue::Queue queue;
    clue::Clusterer<2> clusterer;
    const bool periodicY;
  };

  CLUEstering2D::CLUEstering2D(float dc, float rhoc, float dm, bool periodicY)
      : impl_(std::make_unique<Impl>(dc, rhoc, dm, periodicY)) {}

  CLUEstering2D::~CLUEstering2D() = default;

  std::vector<int> CLUEstering2D::run(const std::vector<float> &x,
                                      const std::vector<float> &y,
                                      const std::vector<float> &weight) {
    const auto n = static_cast<int32_t>(x.size());
    std::vector<int> clusters(n, -1);
    if (n == 0)
      return clusters;
    std::vector<float> coordinates(2 * n);
    std::vector<float> weights(weight);
    std::copy(x.begin(), x.end(), coordinates.begin());
    std::copy(y.begin(), y.end(), coordinates.begin() + n);
    clue::PointsHost<2, float> points(impl_->queue, n, std::span(coordinates), std::span(weights), std::span(clusters));
    if (impl_->periodicY)
      impl_->clusterer.make_clusters(impl_->queue,
                                     points,
                                     clue::PeriodicEuclideanMetric<2, float>(0.f, float(2. * M_PI)),
                                     clue::FlatKernel<float>(1.f));
    else
      impl_->clusterer.make_clusters(
          impl_->queue, points, clue::EuclideanMetric<2, float>{}, clue::FlatKernel<float>(1.f));
    alpaka::wait(impl_->queue);
    return clusters;
  }

}  // namespace ticl
