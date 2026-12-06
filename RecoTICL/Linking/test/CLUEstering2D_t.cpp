#include <cmath>
#include <set>
#include <vector>

#include <catch2/catch_all.hpp>

#include "DataFormats/Common/interface/MultiSpan.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "RecoTICL/Linking/plugins/CLUEstering2D.h"
#include "RecoTICL/Linking/interface/JetRegionPoints.h"

namespace {
  // A trackster with raw energy e at (eta, phi), at |z| 350 cm, with the given layer clusters.
  ticl::Trackster trackster(float e, double eta, double phi, std::vector<unsigned int> lcs) {
    ticl::Trackster t;
    const double z = std::copysign(350., eta);
    const double rho = std::abs(z) / std::sinh(std::abs(eta));
    t.setBarycenter(ticl::Trackster::Vector(rho * std::cos(phi), rho * std::sin(phi), z));
    t.setRawEnergy(e);
    for (auto lc : lcs) {
      t.vertices().push_back(lc);
      t.vertex_multiplicity().push_back(1.f);
    }
    return t;
  }

  std::set<std::set<int>> partition(const std::vector<int> &clusters) {
    std::vector<std::set<int>> sets;
    for (std::size_t i = 0; i < clusters.size(); ++i) {
      if (clusters[i] < 0)
        continue;
      if (sets.size() <= static_cast<std::size_t>(clusters[i]))
        sets.resize(clusters[i] + 1);
      sets[clusters[i]].insert(i);
    }
    return {sets.begin(), sets.end()};
  }
}  // namespace

TEST_CASE("CLUEstering2D: two clusters and an outlier", "[CLUEstering2D]") {
  ticl::CLUEstering2D clue(0.05f, 2.f, 0.10f, true);
  const std::vector<float> x{2.0f, 2.02f, 2.01f, 2.5f, 2.52f, 2.8f};
  const std::vector<float> y{1.0f, 1.01f, 0.99f, 1.0f, 1.02f, 2.0f};
  const std::vector<float> w{10.f, 3.f, 2.f, 8.f, 4.f, 1.f};
  const auto clusters = clue.run(x, y, w);
  CHECK(clusters[5] == -1);
  CHECK(partition(clusters) == std::set<std::set<int>>{{0, 1, 2}, {3, 4}});
  SECTION("the same result on a second call") { CHECK(clue.run(x, y, w) == clusters); }
}

TEST_CASE("CLUEstering2D: a cluster across phi = 0", "[CLUEstering2D]") {
  ticl::CLUEstering2D clue(0.05f, 2.f, 0.10f, true);
  const float twoPi = 2. * M_PI;
  const std::vector<float> x{2.0f, 2.0f, 2.01f};
  const std::vector<float> y{0.01f, twoPi - 0.02f, twoPi - 0.01f};
  const std::vector<float> w{10.f, 5.f, 5.f};
  CHECK(partition(clue.run(x, y, w)) == std::set<std::set<int>>{{0, 1, 2}});
}

TEST_CASE("CLUEstering2D: empty input", "[CLUEstering2D]") {
  ticl::CLUEstering2D clue(0.05f, 2.f, 0.10f, true);
  CHECK(clue.run({}, {}, {}).empty());
}

TEST_CASE("jetRegionPoints: both sides, phi in [0, 2 pi), later collections without shared layer clusters",
          "[CLUEstering2D]") {
  const std::vector<ticl::Trackster> first{trackster(10.f, 2.0, -0.5, {0, 1}), trackster(5.f, -2.2, 1.0, {2})};
  const std::vector<ticl::Trackster> second{
      trackster(1.f, 2.1, -0.5, {1}), trackster(2.f, -2.3, 1.0, {3}), trackster(0.f, 2.4, 0.3, {4})};
  edm::MultiSpan<ticl::Trackster> tracksters;
  tracksters.add(first);
  tracksters.add(second);
  const auto p = ticl::jetRegionPoints(tracksters, 5, false, 0.);
  // Side 1 (z > 0): trackster 0 only; trackster 2 shares layer cluster 1, trackster 4 has no energy.
  CHECK(p.index[1] == std::vector<unsigned int>{0});
  CHECK(p.index[0] == std::vector<unsigned int>{1, 3});
  CHECK_THAT(p.c2[1][0], Catch::Matchers::WithinAbs(2. * M_PI - 0.5, 1e-5));
  CHECK_THAT(p.c1[0][1], Catch::Matchers::WithinAbs(-2.3, 1e-5));
  // On the front face the points keep their direction from the origin.
  const auto f = ticl::jetRegionPoints(tracksters, 5, true, 322.161);
  CHECK_THAT(std::hypot(f.c1[1][0], f.c2[1][0]), Catch::Matchers::WithinRel(322.161 / std::sinh(2.0), 1e-5));
}
