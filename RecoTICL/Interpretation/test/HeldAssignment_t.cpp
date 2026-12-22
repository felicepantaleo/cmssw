#include <cmath>
#include <vector>

#include <catch2/catch_all.hpp>

#include "RecoTICL/Interpretation/interface/HeldAssignment.h"

namespace {
  using namespace ticl::heldAssignment;

  // Three layer clusters at z = 330 cm and two neutral candidates. Candidate 0 holds layer cluster 0 whole and half of
  // layer cluster 1; candidate 1 holds the other half and layer cluster 2, which is far from the others.
  Inputs twoCandidates() {
    Inputs in;
    in.lcEnergy = {2.f, 1.f, 1.f};
    in.lcX = {10.f, 12.f, -100.f};
    in.lcY = {0.f, 0.f, 0.f};
    in.lcZ = {330.f, 330.f, 330.f};
    in.lcTime = {0.f, 0.f, 0.f};
    in.lcTimeError = {-1.f, -1.f, -1.f};
    in.lcCells = {4, 3, 2};
    in.lcHadronic = {0, 0, 0};
    in.lcSilicon = {1, 1, 1};
    in.lcUsable = {1, 1, 1};
    in.lcTrackster = {-1, -1, -1};
    in.candidateEnergy = {2.5f, 1.5f};
    in.candidatePt = {5.f, 5.f};
    in.candidatePdgId = {22, 130};
    in.candidateTrack = {-1, -1};
    in.holderCandidate = {0, 0, 1, 1};
    in.holderLayerCluster = {0, 1, 1, 2};
    in.holderFraction = {1.f, 0.5f, 0.5f, 1.f};
    return in;
  }

  float feature(Batch const& batch, std::size_t pair, std::size_t index) {
    return batch.features[pair * kFeatures + index];
  }
}  // namespace

TEST_CASE("Pairs and features of held layer clusters", "[HeldAssignment]") {
  const auto inputs = twoCandidates();
  const Features features(inputs);
  REQUIRE(features.heldLayerClusters() == std::vector<int>{0, 1, 2});

  Batch batch;
  features.fill(0, 3, batch);
  // The axis of candidate 0 passes at x = 10.4 cm; the axis of candidate 1 is more than 15 cm from every layer cluster.
  REQUIRE(batch.group == std::vector<int64_t>{0, 1});
  REQUIRE(batch.candidate == std::vector<int>{0, 0});
  REQUIRE(batch.features.size() == 2 * kFeatures);
  CHECK(feature(batch, 0, 0) == Catch::Approx(std::log(2.)));
  CHECK(feature(batch, 0, 13) == Catch::Approx(0.4).epsilon(1e-5));
  CHECK(feature(batch, 1, 13) == Catch::Approx(1.6).epsilon(1e-5));
  CHECK(feature(batch, 0, 23) == 1.f);
  CHECK(feature(batch, 1, 23) == 0.5f);
  CHECK(feature(batch, 0, 27) == 1.f);
  // pdgId 22 is electromagnetic
  CHECK(feature(batch, 0, 30) == 1.f);
  // the neighbour of layer cluster 0 is layer cluster 1, at 2 cm; candidate 0 holds half of it
  CHECK(feature(batch, 0, 32) == Catch::Approx(2.));
  CHECK(feature(batch, 0, 34) == Catch::Approx(0.5));

  SECTION("A range gives the same rows") {
    Batch second;
    features.fill(1, 2, second);
    REQUIRE(second.group == std::vector<int64_t>{0});
    for (std::size_t k = 0; k < kFeatures; ++k)
      CHECK(feature(second, 0, k) == feature(batch, 1, k));
  }

  SECTION("A layer cluster moves when it is not whole in its best candidate") {
    const std::vector<float> pair{0.9f, 0.9f}, none{0.05f, 0.05f, 0.f};
    std::vector<Move> moves;
    features.selectMoves(0, batch, pair, none, 0., moves);
    REQUIRE(moves.size() == 1);
    CHECK(moves[0].layerCluster == 1);
    CHECK(moves[0].candidate == 0);
    CHECK(moves[0].confidence == 0.9f);
  }

  SECTION("No move below minConfidence or below the probability of none") {
    std::vector<Move> moves;
    features.selectMoves(0, batch, std::vector<float>{0.9f, 0.9f}, std::vector<float>{0.05f, 0.05f, 0.f}, 0.95, moves);
    CHECK(moves.empty());
    features.selectMoves(0, batch, std::vector<float>{0.3f, 0.3f}, std::vector<float>{0.6f, 0.6f, 0.f}, 0., moves);
    CHECK(moves.empty());
  }
}
