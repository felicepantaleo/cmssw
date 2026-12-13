#ifndef RecoTICL_Interpretation_JetInterpretationAlgo_h
#define RecoTICL_Interpretation_JetInterpretationAlgo_h

// Jet and recovery opinions. A Jet hypothesis holds several tracks and the trackster (or the union of footprints) they
// point to, scored by the balance of E and the summed p. With jet regions, each region with at least two tracks also
// gives a Jet hypothesis on its member tracksters. A recovery hypothesis holds one track and its footprint.

#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "RecoTICL/Interpretation/interface/ExpectedDeposit.h"
#include "RecoTICL/Interpretation/interface/TICLInterpretationAlgoBase.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "RecoTICL/Interpretation/interface/TrackImpact.h"

#include <array>
#include <memory>
#include <vector>

namespace ticl {

  class JetInterpretationAlgo : public TICLInterpretationAlgoBase<reco::Track> {
  public:
    JetInterpretationAlgo(const edm::ParameterSet &conf, edm::ConsumesCollector iC);
    ~JetInterpretationAlgo() override;

    void makeOpinions(const Inputs &input,
                      edm::Handle<MtdHostCollection> inputTiming_h,
                      std::vector<Trackster> &hypothesisTracksters,
                      std::vector<Hypothesis> &hypotheses) override;

    void initialize(const HGCalDDDConstants *hgcons,
                    const ticlgeom::Tools rhtools,
                    const edm::ESHandle<MagneticField> bfieldH,
                    const edm::ESHandle<Propagator> propH) override;

    static void fillPSetDescription(edm::ParameterSetDescription &iDesc);

  private:
    // (eta, phi, z) of a trackster barycenter.
    struct TracksterAxis {
      float eta, phi, z;
    };
    // Centre of the (eta, phi) window of a track: the HGCAL impact, or the outermost momentum.
    struct TrackWindow {
      float eta = 0.f, phi = 0.f, z = 0.f;
    };

    // Windows, trackster axes and footprints of the current event.
    void fillEventCache(const Inputs &input);
    // The window lists of the selected tracks and of the tracksters, from windows_ and tracksterAxes_.
    void fillWindows(std::size_t nTracks);
    void makeRecoveryOpinions(const Inputs &input,
                              std::vector<Trackster> &hypothesisTracksters,
                              std::vector<Hypothesis> &hypotheses) const;
    void makeSharedFootprintOpinions(const Inputs &input,
                                     std::vector<Trackster> &hypothesisTracksters,
                                     std::vector<Hypothesis> &hypotheses) const;
    // A selected track points into the jet region of the nearest (deltaR) member trackster in its window.
    void makeRegionOpinions(const Inputs &input,
                            std::vector<Trackster> &hypothesisTracksters,
                            std::vector<Hypothesis> &hypotheses) const;
    // Recovery footprint of a track: indices of the input tracksters and their summed raw energy.
    std::vector<unsigned> footprint(const Inputs &input, size_t iTrack, float &sumE) const;
    // Transverse distance [cm] from a track to a point: through the HGCAL impact when the propagation succeeded, else
    // along the straight line from the outermost state.
    float trackDistance(const Inputs &input, const reco::Track &tk, size_t iTrack, const Vector &point) const;
    // True when the trackster barycenter is in the delta_tk_ts window of the track.
    bool inTrackWindow(size_t iTrack, unsigned iTs) const;
    const float delta_tk_ts_;
    // Min trackster raw energy for a jet on one trackster.
    const float min_trackster_energy_;
    // Min ratio of the raw energy of a jet footprint to the summed momentum of its tracks.
    const float min_jet_energy_over_p_;
    // Min summed momentum of the tracks of a jet for the min_jet_energy_over_p_ test.
    const float min_jet_min_sum_p_;
    // Recovery footprint: the tracksters in the window within this transverse distance [cm] of the track, nearest
    // first, up to the expected deposit.
    const float recovery_max_distance_;
    // Expected deposit of a track and the band of the raw energy of its recovery footprint, from the producer.
    const ExpectedDeposit expectedDeposit_;

    // Indices of the selected tracks, in increasing order.
    std::vector<unsigned> selectedTracks_;
    std::vector<TrackWindow> windows_;
    std::vector<TracksterAxis> tracksterAxes_;
    // The tracksters in the window of each selected track, in increasing index:
    // windowTracksters_[windowStart_[iTrack]] to windowTracksters_[windowStart_[iTrack + 1] - 1]; and the selected tracks
    // whose window holds each trackster, in increasing index, in the same layout.
    std::vector<unsigned> windowStart_, windowTracksters_;
    std::vector<unsigned> tracksterTrackStart_, tracksterTracks_;
    std::vector<std::vector<unsigned>> footprints_;
    std::vector<float> footprintEnergies_;
  };

}  // namespace ticl

#endif
