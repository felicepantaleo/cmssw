#ifndef RecoTICL_Interpretation_interface_HeldAssignment_h
#define RecoTICL_Interpretation_interface_HeldAssignment_h

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <unordered_map>
#include <vector>

// Inputs of the held-assignment network: the pairs (held layer cluster, candidate) and their features. A layer cluster
// is held when at least one candidate holds a fraction of it.
namespace ticl::heldAssignment {

  inline constexpr std::size_t kFeatures = 58;

  // The state of one event, as columns. The network is trained on these columns with a mantissa of 14 bits: fill the
  // float columns through reducedPrecision().
  struct Inputs {
    // layer clusters
    std::vector<float> lcEnergy, lcX, lcY, lcZ, lcTime, lcTimeError;
    std::vector<int> lcCells;
    std::vector<uint8_t> lcHadronic, lcSilicon, lcUsable;
    std::vector<int> lcTrackster;  // the first final trackster that holds the layer cluster, -1 for none
    // final tracksters
    std::vector<float> tsRawEnergy, tsRawEmEnergy, tsX, tsY, tsZ, tsEmProbability, tsHadProbability;
    // tracks with an impact on the HGCAL front: key in the track collection, momentum, relative momentum error,
    // impact position and slopes dx/dz, dy/dz
    std::vector<int> trackKey;
    std::vector<float> trackP, trackPError, trackX, trackY, trackZ, trackDxDz, trackDyDz;
    // candidates; candidateTrack is the key of the track, -1 for none
    std::vector<float> candidateEnergy, candidatePt;
    std::vector<int> candidatePdgId, candidateTrack;
    // holders: candidate, layer cluster and the fraction that the candidate holds; each pair is given once
    std::vector<int> holderCandidate, holderLayerCluster;
    std::vector<float> holderFraction;
  };

  float reducedPrecision(double value);

  // The pairs of a range of held layer clusters, ordered by layer cluster and then by distance.
  struct Batch {
    int64_t groups = 0;           // number of layer clusters in the range
    std::vector<int64_t> group;   // position of the layer cluster in the range
    std::vector<int> candidate;   // candidate of the pair
    std::vector<float> features;  // [pairs, kFeatures], row-major
    void clear() {
      groups = 0;
      group.clear();
      candidate.clear();
      features.clear();
    }
  };

  struct Move {
    int layerCluster;
    int candidate;
    float confidence;
  };

  // The state of one event for the features. It keeps a reference to the inputs: they must outlive it.
  class Features {
  public:
    // Throws when the columns of a group have different sizes, a holder is out of range, a held layer cluster has a
    // position that is not finite, or the held layer clusters are too far apart for the cell grid.
    explicit Features(Inputs const& inputs);
    Features(Inputs&&) = delete;

    // The held layer clusters, in increasing order.
    std::vector<int> const& heldLayerClusters() const { return held_; }

    // Fills the pairs and the features of the held layer clusters [first, end) of heldLayerClusters() and returns
    // end. The range stops at last, or before the layer cluster whose pairs would make the batch larger than maxPairs;
    // a batch without pairs takes the next layer cluster with all its pairs.
    std::size_t fill(std::size_t first, std::size_t last, std::size_t maxPairs, Batch& batch) const;

    // Appends the moves of the held layer clusters of the batch that fill() made from first: a layer cluster moves
    // whole to the pair with the highest probability, when that probability is above the probability of "none" (one
    // value per layer cluster of the range), is at least minConfidence, and the layer cluster is not already whole in
    // that candidate.
    void selectMoves(std::size_t first,
                     Batch const& batch,
                     std::span<const float> pairProbability,
                     std::span<const float> noneProbability,
                     double minConfidence,
                     std::vector<Move>& moves) const;

  private:
    double holderFraction(int layerCluster, int candidate) const;
    double tracksterShare(int trackster, int candidate) const;

    Inputs const& in_;
    std::size_t nL_, nC_, nT_;
    std::vector<double> e_, x_, y_, z_;
    std::vector<int> held_;
    // holders of each layer cluster, in the order of the inputs
    std::vector<uint32_t> holderStart_, holderOrder_;
    std::vector<double> holderEnergy_;
    // candidates
    std::vector<std::array<double, 4>> axis_;  // x = axis[0] z + axis[2], y = axis[1] z + axis[3]
    std::array<std::vector<int>, 2> seeds_;    // usable candidates of the negative and of the positive endcap
    std::vector<int> trackRow_, nHolders_;
    std::vector<float> momentum_, trackMomentum_, momentumError_;
    std::vector<double> energy_, barycentreZ_, hadEnergy_, spread_, timeWeight_, timeSum_, depthEnergy_;
    std::vector<std::array<double, 3>> depth_;
    // tracksters
    std::unordered_map<uint64_t, double> tracksterEnergyInCandidate_;
    std::vector<double> tracksterHeldEnergy_;
    std::vector<int> tracksterCandidates_;
    // layer clusters
    std::vector<double> time_, timeInverseVariance_;
    std::vector<uint8_t> hasTime_, depthBin_;
    // held layer clusters in cells of (x, y, z / 2)
    std::array<int, 3> cells_{};
    std::array<double, 3> cellOrigin_{};
    std::vector<uint32_t> cellStart_, cellContent_;
  };

  // Appends the signature of one candidate: the key of its track plus 1 (0 for trackKey -1), the number of its layer
  // clusters with a fraction above 0 and the sum of their indices (unsigned wrap).
  void appendCandidateSignature(int trackKey,
                                std::map<unsigned int, float> const& fractions,
                                std::vector<unsigned int>& signature);

  // Applies the moves to the layer cluster fractions of the candidates: movedLayerCluster[i] leaves every candidate and
  // goes whole to the candidate destination[i]. A destination is an index in the list of the kept candidates: the
  // candidates with a track (trackKey not -1) or with a fraction above 0. Throws when signature is not the signature
  // of the kept candidates, or when a move is out of range.
  void applyMoves(std::vector<std::map<unsigned int, float>>& fractions,
                  std::span<const int> trackKey,
                  std::span<const int> movedLayerCluster,
                  std::span<const int> destination,
                  std::span<const unsigned int> signature,
                  std::size_t nLayerClusters);

}  // namespace ticl::heldAssignment

#endif
