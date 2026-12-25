#ifndef RecoTICL_Interpretation_interface_HeldAssignment_h
#define RecoTICL_Interpretation_interface_HeldAssignment_h

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

// Inputs of the held-assignment network: the pairs (held layer cluster, candidate) and their features. A layer cluster
// is held when at least one candidate holds a fraction of it.
namespace ticl::heldAssignment {

  inline constexpr std::size_t kFeatures = 58;

  // The state of one event. The network is trained with a mantissa of 14 bits: fill the floats through
  // reducedPrecision().
  struct LayerCluster {
    float energy = 0.f, x = 0.f, y = 0.f, z = 0.f;
    float time = 0.f, timeError = -1.f;
    int cells = 1;
    bool hadronic = false, silicon = true, usable = true;
    int trackster = -1;  // the first final trackster that holds the layer cluster, -1 for none
  };
  struct FinalTrackster {
    float rawEnergy = 0.f, rawEmEnergy = 0.f, x = 0.f, y = 0.f, z = 0.f, emProbability = 0.f, hadProbability = 0.f;
  };
  struct Candidate {
    float energy = 0.f, pt = 0.f;
    int pdgId = 0;
    bool hasTrack = false;
    // A track with an impact on the HGCAL front: momentum, relative momentum error, impact position and slopes.
    bool hasImpact = false;
    float trackP = 0.f, trackPError = 0.f, trackX = 0.f, trackY = 0.f, trackZ = 0.f, trackDxDz = 0.f, trackDyDz = 0.f;
  };
  // The fraction of a layer cluster that a candidate holds; each pair is given once.
  struct Holder {
    int candidate, layerCluster;
    float fraction;
  };
  struct Inputs {
    std::vector<LayerCluster> layerClusters;
    std::vector<FinalTrackster> tracksters;
    std::vector<Candidate> candidates;
    std::vector<Holder> holders;  // in increasing order of candidate
  };

  float reducedPrecision(double value);

  // Pairs of consecutive held layer clusters, ordered by layer cluster and then by distance.
  struct Batch {
    std::vector<int> layerCluster;  // the layer cluster of each group of pairs
    std::vector<int64_t> group;     // the group of each pair
    std::vector<int> candidate;     // the candidate of each pair
    std::vector<float> features;    // [pairs, kFeatures], row-major
  };

  struct Move {
    int layerCluster;
    int candidate;
    float confidence;
  };

  // The state of one event for the features. It keeps a reference to the inputs: they must outlive it.
  class Features {
  public:
    // Throws when a holder is out of range.
    explicit Features(Inputs const& inputs);
    Features(Inputs&&) = delete;

    // The held layer clusters with a finite position, in increasing order.
    std::vector<int> const& heldLayerClusters() const { return held_; }

    // Fills the pairs and the features of the layer clusters [first, end) of heldLayerClusters() and returns end. The
    // range stops before the layer cluster whose pairs would make the batch larger than maxPairs; a batch without pairs
    // takes the next layer cluster with all its pairs. A layer cluster that cannot move gives no pair.
    std::size_t fill(std::size_t first, std::size_t maxPairs, Batch& batch) const;

    // Appends the moves of the layer clusters of the batch: a layer cluster moves whole to the pair with the highest
    // probability, when that probability is above the probability of "none" (one value per group), is at least
    // minConfidence, and the layer cluster is not already whole in that candidate.
    void selectMoves(Batch const& batch,
                     std::span<const float> pairProbability,
                     std::span<const float> noneProbability,
                     double minConfidence,
                     std::vector<Move>& moves) const;

  private:
    static constexpr int kDepthBins = 64;  // bins of 6 cm in |z| from 320 cm

    struct LayerClusterState {
      double time = 0.;                 // without the flight from the origin
      double timeInverseVariance = 0.;  // 0: no time
      int depthBin = 0;
    };
    struct CandidateState {
      double energy = 0., hadEnergy = 0., barycentreZ = 0.;
      double timeWeight = 0., timeSum = 0.;
      double spread = 0.;                            // energy-weighted squared distance from the axis
      std::array<double, 4> axis{{0., 0., 0., 0.}};  // x = axis[0] z + axis[2], y = axis[1] z + axis[3]
      std::array<double, 3> depth{{0., 0., 0.}};     // |z| at 10, 50 and 90% of the energy
      std::array<double, kDepthBins> depthEnergy{};
      int holders = 0;
      float momentum = 0.f, trackMomentum = 0.f, momentumError = 0.f;
      float logMomentum = 0.f, logTrackMomentum = 0.f;
      double logEnergy = 0., logHolders = 0., energyOverMomentum = 0., hadFraction = 0.;
    };
    struct TracksterState {
      double heldEnergy = 0.;
      std::vector<std::pair<int, double>> candidates;  // the candidates that share it and their energy of it
    };
    // A candidate that holds a layer cluster.
    struct Share {
      int candidate;
      float fraction;
      double energy;
    };
    // A held layer cluster in the grid of the neighbours.
    struct Neighbour {
      double x, y, scaledZ, energy;
      int layerCluster;
    };

    void fillCandidates(std::vector<std::vector<int>>& endcaps);
    void fillDepths();
    void fillAxisGrid(std::vector<std::vector<int>> const& endcaps);
    void fillNeighbourGrid();

    std::span<const Share> sharesOf(int layerCluster) const {
      return {shares_.data() + shareStart_[layerCluster], shares_.data() + shareStart_[layerCluster + 1]};
    }
    // The candidate that holds the layer cluster whole, -1 for none.
    int wholeHolder(int layerCluster) const;
    double energyOverTrackMomentum(CandidateState const& candidate, double added) const;

    Inputs const& in_;
    std::vector<int> held_;
    std::vector<LayerClusterState> layerClusters_;
    std::vector<CandidateState> candidates_;
    std::vector<TracksterState> tracksters_;
    std::vector<uint32_t> shareStart_;  // shares of each layer cluster
    std::vector<Share> shares_;
    std::vector<uint32_t> axisStart_;  // candidates near each cell of (endcap, |z|, x, y)
    std::vector<int> axisCandidates_;
    std::vector<uint32_t> neighbourStart_;  // held layer clusters of each cell of (x, y, z / 2)
    std::vector<Neighbour> neighbours_;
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
