#include <cmath>
#include <vector>

#include <catch2/catch_all.hpp>

#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"
#include "RecoTICL/Interpretation/interface/RegionalBalance.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {
  constexpr int kJet = static_cast<int>(ticl::TrackMode::kJetMember);

  // A trackster with raw energy e at (eta, phi), at |z| 350 cm.
  ticl::Trackster trackster(float e, double eta, double phi, std::vector<unsigned int> lcs = {}) {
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
}  // namespace

TEST_CASE("regional balance: gate, neutral region and residual", "[RegionalBalance]") {
  // Final tracksters: 0 and 1 are referenced by a jet member, 2 is a neutral.
  const std::vector<ticl::Trackster> finals{
      trackster(60.f, 2.0, 0.5), trackster(40.f, 2.0, 2.5), trackster(5.f, -2.2, 1.)};
  const std::vector<int> trackToTrackster{0, 1, 0, -1};
  const std::vector<int> trackMode{kJet, kJet, kJet, 1};
  const auto refMode = ticl::referenceTrackModes(finals.size(), trackToTrackster, trackMode, {2});
  CHECK(refMode == std::vector<int>{kJet, kJet, 0});

  SECTION("one region passes the gate, one is below it") {
    const auto passing = ticl::passingRegions(refMode, {25., 15., 0.}, 20., true);
    CHECK(passing == std::vector<char>{1, 0, 0});
    // A neutral at dR 0.1 of region 0 goes into it; a neutral at dR 0.3 stays outside; region 1 does not pass.
    CHECK(ticl::nearestPassingRegion(finals, passing, 2.1, 0.5, 0.2) == 0);
    CHECK(ticl::nearestPassingRegion(finals, passing, 2.3, 0.5, 0.2) == -1);
    CHECK(ticl::nearestPassingRegion(finals, passing, 2.0, 2.5, 0.2) == -1);
  }

  SECTION("no region without a valid vertex") {
    CHECK(ticl::passingRegions(refMode, {25., 25., 25.}, 20., false) == std::vector<char>{0, 0, 0});
  }

  SECTION("the neutral of a region") {
    ticl::RegionEnergy region;
    region.addCalo(finals[0]);
    region.addCalo(trackster(20.f, 2.0, 0.5));
    const double p = 30.;
    region.eTrack += ticl::regionalExpectedDeposit(p, 0.2041, 0.0915);
    CHECK_THAT(region.eTrack, WithinRel((0.2041 + 0.0915 * std::log(p)) * p, 1e-12));
    const auto p4 = ticl::regionalNeutralP4(region);
    REQUIRE(p4.has_value());
    CHECK_THAT(p4->energy(), WithinRel(80. - region.eTrack, 1e-12));
    CHECK_THAT(p4->mass(), WithinAbs(0., 1e-6));
    CHECK_THAT(p4->eta(), WithinAbs(2.0, 1e-6));
    CHECK_THAT(p4->phi(), WithinAbs(0.5, 1e-6));
  }

  SECTION("no neutral when the expected deposits reach the calorimeter energy") {
    ticl::RegionEnergy region;
    region.addCalo(trackster(10.f, 2.0, 0.5));
    region.eTrack = 12.;
    CHECK_FALSE(ticl::regionalNeutralP4(region).has_value());
  }
}

TEST_CASE("regional balance: dropped energy of a final trackster", "[RegionalBalance]") {
  std::vector<reco::CaloCluster> lcs(3);
  for (std::size_t i = 0; i < lcs.size(); ++i)
    lcs[i].setEnergy(10. * (i + 1));
  // Final 0 holds the three layer clusters; a candidate trackster takes layer cluster 0 and half of layer cluster 1.
  const std::vector<ticl::Trackster> finals{trackster(60.f, 2.0, 0.5, {0, 1, 2}), trackster(1.f, 2.5, 1., {})};
  std::vector<float> candidateSums(lcs.size(), 0.f);
  auto candidate = trackster(15.f, 2.0, 0.5, {0, 1});
  candidate.vertex_multiplicity()[1] = 2.f;
  ticl::addLayerClusterFractions(candidate, candidateSums);
  CHECK(candidateSums == std::vector<float>{1.f, 0.5f, 0.f});
  const auto dropped = ticl::droppedEnergies(finals, lcs, candidateSums);
  CHECK_THAT(dropped[0], WithinAbs(0.5 * 20. + 30., 1e-5));
  CHECK(dropped[1] == 0.);
  // A layer cluster outside the collection is an error.
  std::vector<float> small(1, 0.f);
  CHECK_THROWS(ticl::addLayerClusterFractions(candidate, small));
}

TEST_CASE("jet regions: the region of a neutral and the nearest point of a track", "[RegionalBalance]") {
  std::vector<reco::CaloCluster> lcs(4);
  for (std::size_t i = 0; i < lcs.size(); ++i)
    lcs[i].setEnergy(10.);
  const std::vector<int> lcRegion{0, 0, 1, -1};
  SECTION("more than half of the layer-cluster energy in one region") {
    const auto t = trackster(30.f, 2.0, 0.5, {0, 1, 2});
    CHECK(ticl::regionOfTracksters({&t}, lcs, lcRegion) == 0);
  }
  SECTION("half of the energy is not enough") {
    const auto t = trackster(20.f, 2.0, 0.5, {0, 3});
    CHECK(ticl::regionOfTracksters({&t}, lcs, lcRegion) == -1);
  }
  SECTION("nearest point within the distance, across phi = 0") {
    const std::vector<float> x{2.0f, 2.0f, 2.5f};
    const std::vector<float> y{0.02f, 3.0f, 6.2f};
    const std::vector<char> use{1, 1, 0};
    const ticl::NearestPointGrid grid(x, y, use, 0.1, true);
    CHECK(grid.nearest(2.0, -0.03) == 0);
    CHECK(grid.nearest(2.0, 3.05) == 1);
    // The point at 6.2 is not used, and nothing is within 0.1 of (2.5, -0.08).
    CHECK(grid.nearest(2.5, -0.08) == -1);
    CHECK(grid.nearest(2.2, 0.02) == -1);
  }
  SECTION("no point") {
    const std::vector<float> none;
    const ticl::NearestPointGrid grid(none, none, {}, 0.1, false);
    CHECK(grid.nearest(0., 0.) == -1);
  }
}
