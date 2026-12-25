#include <algorithm>
#include <limits>
#include <map>
#include <vector>

#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "PhysicsTools/PyTorch/interface/Model.h"
#include "RecoTICL/Interpretation/interface/HeldAssignment.h"

// after the torch headers, which define macros with the names of catch2
#include <catch2/catch_all.hpp>

namespace {
  using namespace ticl::heldAssignment;

  // Three layer clusters at z = 330 cm and two neutral candidates. Candidate 0 holds layer cluster 0 whole and half of
  // layer cluster 1; candidate 1 holds the other half and layer cluster 2, which is far from the others.
  Inputs twoCandidates() {
    Inputs in;
    in.layerClusters = {{.energy = 2.f, .x = 10.f, .z = 330.f, .cells = 4},
                        {.energy = 1.f, .x = 12.f, .z = 330.f, .cells = 3},
                        {.energy = 1.f, .x = -100.f, .z = 330.f, .cells = 2}};
    in.candidates = {{.energy = 2.5f, .pt = 5.f, .pdgId = 22}, {.energy = 1.5f, .pt = 5.f, .pdgId = 130}};
    in.holders = {{0, 0, 1.f}, {0, 1, 0.5f}, {1, 1, 0.5f}, {1, 2, 1.f}};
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

  // The axis of candidate 0 passes at x = 10.4 cm; the axis of candidate 1 is more than 15 cm from every layer
  // cluster. Layer cluster 0 is whole in its only candidate, so it gives no pair.
  Batch batch;
  REQUIRE(features.fill(0, kNoLimit, batch) == 3);
  REQUIRE(batch.layerCluster == std::vector<int>{1});
  REQUIRE(batch.group == std::vector<int64_t>{0});
  REQUIRE(batch.candidate == std::vector<int>{0});
  REQUIRE(batch.features.size() == kFeatures);
  CHECK(feature(batch, 0, 0) == Catch::Approx(0.).margin(1e-6));
  CHECK(feature(batch, 0, 13) == Catch::Approx(1.6).epsilon(1e-5));
  CHECK(feature(batch, 0, 23) == 0.5f);
  CHECK(feature(batch, 0, 27) == 1.f);
  // pdgId 22 is electromagnetic
  CHECK(feature(batch, 0, 30) == 1.f);
  // the neighbour of layer cluster 1 is layer cluster 0, at 2 cm; candidate 0 holds it whole
  CHECK(feature(batch, 0, 32) == Catch::Approx(2.));
  CHECK(feature(batch, 0, 34) == Catch::Approx(1.));

  SECTION("A layer cluster moves when it is not whole in its best candidate") {
    std::vector<Move> moves;
    features.selectMoves(batch, std::vector<float>{0.9f}, std::vector<float>{0.05f}, 0., moves);
    REQUIRE(moves.size() == 1);
    CHECK(moves[0].layerCluster == 1);
    CHECK(moves[0].candidate == 0);
    CHECK(moves[0].confidence == 0.9f);
  }

  SECTION("No move below minConfidence or below the probability of none") {
    std::vector<Move> moves;
    features.selectMoves(batch, std::vector<float>{0.9f}, std::vector<float>{0.05f}, 0.95, moves);
    features.selectMoves(batch, std::vector<float>{0.3f}, std::vector<float>{0.6f}, 0., moves);
    CHECK(moves.empty());
  }

  SECTION("The probabilities must have one value per pair and one value of none per layer cluster") {
    std::vector<Move> moves;
    CHECK_THROWS_AS(features.selectMoves(batch, {}, std::vector<float>{0.05f}, 0., moves), cms::Exception);
    CHECK_THROWS_AS(features.selectMoves(batch, std::vector<float>{0.9f}, {}, 0., moves), cms::Exception);
    CHECK(moves.empty());
  }
}

TEST_CASE("The candidates of a layer cluster are all candidates with the axis within 15 cm", "[HeldAssignment]") {
  // Axes along a line in x, at 7 cm from each other at z = 400 cm, in both endcaps; one layer cluster in each endcap.
  Inputs in;
  constexpr int nCandidates = 80;
  for (const float side : {-1.f, 1.f})
    for (int c = 0; c < nCandidates; ++c) {
      const float x = -276.5f + 7.f * c;
      in.candidates.push_back({.energy = 5.f, .pt = 5.f, .pdgId = 130});
      in.layerClusters.push_back({.energy = 5.f, .x = x, .y = 20.f, .z = side * 400.f});
      in.holders.push_back({static_cast<int>(in.candidates.size()) - 1, static_cast<int>(in.holders.size()), 1.f});
    }
  const Features features(in);
  Batch batch;
  REQUIRE(features.fill(0, 1000000, batch) == in.layerClusters.size());
  std::vector<std::vector<int>> found(in.layerClusters.size());
  for (std::size_t k = 0; k < batch.group.size(); ++k)
    found[batch.layerCluster[batch.group[k]]].push_back(batch.candidate[k]);
  for (int l = 0; l < static_cast<int>(found.size()); ++l) {
    std::sort(found[l].begin(), found[l].end());
    std::vector<int> expected;
    for (int c = l - 2; c <= l + 2; ++c)
      if (c >= 0 && c < static_cast<int>(found.size()) && c / nCandidates == l / nCandidates)
        expected.push_back(c);
    CHECK(found[l] == expected);
  }
}

TEST_CASE("A batch of pairs stops at the limit", "[HeldAssignment]") {
  // Layer cluster 2 is near the others: the axes of the two candidates are within 15 cm of every layer cluster.
  auto inputs = twoCandidates();
  inputs.layerClusters[2].x = 14.f;
  const Features features(inputs);
  Batch all;
  REQUIRE(features.fill(0, kNoLimit, all) == 3);
  REQUIRE(all.layerCluster == std::vector<int>{0, 1, 2});
  REQUIRE(all.group == std::vector<int64_t>{0, 0, 1, 1, 2, 2});

  Batch batch;
  SECTION("A layer cluster with more pairs than the limit is taken alone") {
    for (std::size_t first = 0; first < 3; ++first) {
      REQUIRE(features.fill(first, 1, batch) == first + 1);
      REQUIRE(batch.layerCluster == std::vector<int>{static_cast<int>(first)});
      REQUIRE(batch.group == std::vector<int64_t>{0, 0});
    }
  }

  SECTION("The range stops before the layer cluster that exceeds the limit") {
    REQUIRE(features.fill(0, 3, batch) == 1);
    REQUIRE(features.fill(0, 5, batch) == 2);
    REQUIRE(features.fill(0, 4, batch) == 2);
    REQUIRE(batch.group == std::vector<int64_t>{0, 0, 1, 1});
    REQUIRE(features.fill(2, 5, batch) == 3);
    REQUIRE(batch.group == std::vector<int64_t>{0, 0});
    // the rows do not depend on the range
    for (std::size_t pair = 0; pair < 2; ++pair) {
      CHECK(batch.candidate[pair] == all.candidate[4 + pair]);
      for (std::size_t k = 0; k < kFeatures; ++k)
        CHECK(feature(batch, pair, k) == feature(all, 4 + pair, k));
    }
  }
}

TEST_CASE("Inputs that the features do not use", "[HeldAssignment]") {
  auto inputs = twoCandidates();

  SECTION("A holder out of range is refused") {
    inputs.holders[3].layerCluster = 3;
    CHECK_THROWS_AS(Features(inputs), cms::Exception);
  }

  SECTION("A layer cluster with a position that is not finite does not move") {
    inputs.layerClusters[1].z = std::numeric_limits<float>::quiet_NaN();
    inputs.layerClusters[0].x = std::numeric_limits<float>::infinity();
    const Features features(inputs);
    CHECK(features.heldLayerClusters() == std::vector<int>{2});
    Batch batch;
    CHECK(features.fill(0, kNoLimit, batch) == 1);
  }

  SECTION("A layer cluster outside HGCAL does not move") {
    inputs.layerClusters[1].x = 3.e9f;
    inputs.layerClusters[2].z = 10.f;
    const Features features(inputs);
    Batch batch;
    CHECK(features.fill(0, kNoLimit, batch) == 3);
    CHECK(batch.group.empty());
  }
}

TEST_CASE("The network gives a probability for each pair and for no candidate", "[HeldAssignment]") {
  auto inputs = twoCandidates();
  inputs.layerClusters[2].x = 14.f;
  const Features features(inputs);
  Batch batch;
  features.fill(0, kNoLimit, batch);
  const auto nPairs = static_cast<int64_t>(batch.group.size());
  const auto nGroups = static_cast<int64_t>(batch.layerCluster.size());
  cms::torch::Model model(
      edm::FileInPath("RecoTICL/Interpretation/data/heldAssignment/heldAssignment_s1.pt").fullPath());
  std::vector<torch::IValue> in{
      torch::from_blob(batch.features.data(), {nPairs, static_cast<int64_t>(kFeatures)}, torch::kFloat),
      torch::from_blob(batch.group.data(), {nPairs}, torch::kLong),
      nGroups};
  const auto out = model.forward(in).toTuple();
  const auto pair = out->elements()[0].toTensor(), none = out->elements()[1].toTensor();
  REQUIRE(pair.numel() == nPairs);
  REQUIRE(none.numel() == nGroups);
  std::vector<float> sum(none.data_ptr<float>(), none.data_ptr<float>() + nGroups);
  for (int64_t k = 0; k < nPairs; ++k) {
    CHECK(pair.data_ptr<float>()[k] >= 0.f);
    sum[batch.group[k]] += pair.data_ptr<float>()[k];
  }
  for (const float s : sum)
    CHECK(s == Catch::Approx(1.).epsilon(1e-5));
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
