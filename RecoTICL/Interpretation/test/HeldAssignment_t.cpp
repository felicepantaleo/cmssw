#include <cmath>
#include <limits>
#include <map>
#include <vector>

#include <catch2/catch_all.hpp>

#include "FWCore/Utilities/interface/Exception.h"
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

  constexpr std::size_t kNoLimit = 16384;

  using Fractions = std::vector<std::map<unsigned int, float>>;

  // Candidate 0 holds layer cluster 0 and half of layer cluster 1. Candidate 1 holds nothing and candidate 3 holds
  // only a fraction of 0: the chain does not keep them. Candidate 2 has the track 7 and holds the other half of layer
  // cluster 1 and layer cluster 2. Candidate 4 has the track 3 and a fraction of 0.
  Fractions fiveCandidates() { return {{{0, 1.f}, {1, 0.5f}}, {}, {{1, 0.5f}, {2, 1.f}}, {{3, 0.f}}, {{2, 0.f}}}; }
  const std::vector<int> kTrackKey{-1, -1, 7, -1, 3};
  const std::vector<unsigned int> kSignature{0, 2, 1, 8, 2, 3, 4, 0, 0};
  constexpr std::size_t kLayerClusters = 4;
}  // namespace

TEST_CASE("Pairs and features of held layer clusters", "[HeldAssignment]") {
  const auto inputs = twoCandidates();
  const Features features(inputs);
  REQUIRE(features.heldLayerClusters() == std::vector<int>{0, 1, 2});

  Batch batch;
  REQUIRE(features.fill(0, 3, kNoLimit, batch) == 3);
  REQUIRE(batch.groups == 3);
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
    REQUIRE(features.fill(1, 2, kNoLimit, second) == 2);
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

  SECTION("The probabilities must have one value per pair and one value of none per layer cluster") {
    std::vector<Move> moves;
    const std::vector<float> pair{0.9f, 0.9f}, none{0.05f, 0.05f, 0.f};
    CHECK_THROWS_AS(features.selectMoves(0, batch, std::vector<float>{0.9f}, none, 0., moves), cms::Exception);
    CHECK_THROWS_AS(features.selectMoves(0, batch, pair, std::vector<float>{0.05f, 0.05f}, 0., moves), cms::Exception);
    CHECK(moves.empty());
  }
}

TEST_CASE("A batch of pairs stops at the limit", "[HeldAssignment]") {
  // Layer cluster 2 is now near the others: the axes of the two candidates are within 15 cm of every layer cluster.
  auto inputs = twoCandidates();
  inputs.lcX[2] = 14.f;
  const Features features(inputs);
  Batch all;
  REQUIRE(features.fill(0, 3, kNoLimit, all) == 3);
  REQUIRE(all.group == std::vector<int64_t>{0, 0, 1, 1, 2, 2});

  Batch batch;
  SECTION("A layer cluster with more pairs than the limit is taken alone") {
    for (std::size_t first = 0; first < 3; ++first) {
      REQUIRE(features.fill(first, 3, 1, batch) == first + 1);
      REQUIRE(batch.groups == 1);
      REQUIRE(batch.group == std::vector<int64_t>{0, 0});
    }
  }

  SECTION("The range stops before the layer cluster that exceeds the limit") {
    REQUIRE(features.fill(0, 3, 3, batch) == 1);
    REQUIRE(features.fill(0, 3, 4, batch) == 2);
    REQUIRE(features.fill(0, 3, 5, batch) == 2);
    REQUIRE(batch.groups == 2);
    REQUIRE(batch.group == std::vector<int64_t>{0, 0, 1, 1});
    REQUIRE(features.fill(2, 3, 5, batch) == 3);
    REQUIRE(batch.group == std::vector<int64_t>{0, 0});
    // the rows do not depend on the range
    for (std::size_t pair = 0; pair < 2; ++pair) {
      CHECK(batch.candidate[pair] == all.candidate[4 + pair]);
      for (std::size_t k = 0; k < kFeatures; ++k)
        CHECK(feature(batch, pair, k) == feature(all, 4 + pair, k));
    }
  }
}

TEST_CASE("The features refuse bad inputs", "[HeldAssignment]") {
  auto inputs = twoCandidates();

  SECTION("Columns of different sizes") {
    inputs.lcTimeError.pop_back();
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
  }

  SECTION("A holder out of range") {
    inputs.holderLayerCluster[3] = 3;
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
  }

  SECTION("A held layer cluster with a position that is not finite") {
    inputs.lcZ[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
    inputs.lcZ[1] = 330.f;
    inputs.lcX[0] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
  }

  SECTION("A layer cluster that is not held can have any position") {
    inputs.holderCandidate.pop_back();
    inputs.holderLayerCluster.pop_back();
    inputs.holderFraction.pop_back();
    inputs.lcX[2] = std::numeric_limits<float>::quiet_NaN();
    inputs.lcZ[2] = std::numeric_limits<float>::quiet_NaN();
    const Features features(inputs);
    CHECK(features.heldLayerClusters() == std::vector<int>{0, 1});
  }

  SECTION("Held layer clusters too far apart for the cell grid") {
    inputs.lcX[2] = 3.e9f;
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
  }
}

TEST_CASE("Signature of the candidates", "[HeldAssignment]") {
  std::vector<unsigned int> signature;
  // a fraction of 0 does not count
  appendCandidateSignature(-1, {{4, 1.f}, {9, 0.f}, {11, 0.25f}}, signature);
  appendCandidateSignature(6, {}, signature);
  // the sum of the indices wraps
  appendCandidateSignature(-1, {{4000000000u, 1.f}, {500000000u, 1.f}}, signature);
  CHECK(signature == std::vector<unsigned int>{0, 2, 15, 7, 0, 0, 0, 2, 205032704u});
}

TEST_CASE("Moves of layer clusters between the kept candidates", "[HeldAssignment]") {
  auto fractions = fiveCandidates();

  SECTION("The destination is an index in the list of the kept candidates") {
    // the kept candidates are 0, 2 and 4: the destination 1 is candidate 2
    applyMoves(fractions, kTrackKey, std::vector<int>{1}, std::vector<int>{1}, kSignature, kLayerClusters);
    CHECK(fractions == Fractions{{{0, 1.f}}, {}, {{1, 1.f}, {2, 1.f}}, {{3, 0.f}}, {{2, 0.f}}});
  }

  SECTION("The layer cluster leaves every candidate, also with a fraction of 0") {
    applyMoves(fractions, kTrackKey, std::vector<int>{2, 3}, std::vector<int>{0, 2}, kSignature, kLayerClusters);
    CHECK(fractions == Fractions{{{0, 1.f}, {1, 0.5f}, {2, 1.f}}, {}, {{1, 0.5f}}, {}, {{3, 1.f}}});
  }

  SECTION("No move") {
    applyMoves(fractions, kTrackKey, {}, {}, kSignature, kLayerClusters);
    CHECK(fractions == fiveCandidates());
  }

  SECTION("The moves of another list of candidates are refused") {
    using Catch::Matchers::ContainsSubstring;
    const std::vector<int> moved{1}, destination{1};
    // candidate 2 has another layer cluster
    std::vector<unsigned int> other{0, 2, 1, 8, 2, 4, 4, 0, 0};
    CHECK_THROWS_WITH(
        applyMoves(fractions, kTrackKey, moved, destination, other, kLayerClusters),
        ContainsSubstring("another list of candidates") && ContainsSubstring("the first candidate that differs is 1"));
    // one candidate more, one candidate less
    other = kSignature;
    other.insert(other.end(), {0, 1, 3});
    CHECK_THROWS_WITH(applyMoves(fractions, kTrackKey, moved, destination, other, kLayerClusters),
                      ContainsSubstring("this list has 3 candidates, the list of the moves has 4"));
    other.assign(kSignature.begin(), kSignature.begin() + 6);
    CHECK_THROWS_WITH(applyMoves(fractions, kTrackKey, moved, destination, other, kLayerClusters),
                      ContainsSubstring("another list of candidates"));
    // the candidate with only a fraction of 0 has no signature
    other = {0, 2, 1, 8, 2, 3, 0, 0, 0, 4, 0, 0};
    CHECK_THROWS_WITH(applyMoves(fractions, kTrackKey, moved, destination, other, kLayerClusters),
                      ContainsSubstring("another list of candidates"));
    CHECK(fractions == fiveCandidates());
  }

  SECTION("A move out of range is refused") {
    using Catch::Matchers::ContainsSubstring;
    CHECK_THROWS_WITH(
        applyMoves(fractions, kTrackKey, std::vector<int>{4}, std::vector<int>{0}, kSignature, kLayerClusters),
        ContainsSubstring("the layer cluster 4 is out of range"));
    CHECK_THROWS_WITH(
        applyMoves(fractions, kTrackKey, std::vector<int>{-1}, std::vector<int>{0}, kSignature, kLayerClusters),
        ContainsSubstring("the layer cluster -1 is out of range"));
    CHECK_THROWS_WITH(
        applyMoves(fractions, kTrackKey, std::vector<int>{1}, std::vector<int>{3}, kSignature, kLayerClusters),
        ContainsSubstring("the destination candidate 3 is out of range"));
    CHECK_THROWS_WITH(
        applyMoves(fractions, kTrackKey, std::vector<int>{1}, std::vector<int>{-1}, kSignature, kLayerClusters),
        ContainsSubstring("the destination candidate -1 is out of range"));
    CHECK_THROWS_AS(
        applyMoves(fractions, kTrackKey, std::vector<int>{1, 2}, std::vector<int>{0}, kSignature, kLayerClusters),
        cms::Exception);
  }
}
