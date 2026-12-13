// Author: Felice Pantaleo (CERN) - felice.pantaleo@cern.ch
// Date: 10/2026
//
// Candidate assembly: the TICLCandidates from the final tracksters and the per-track assignment maps of
// TICLInterpretationProducer. The GSF tracks are downstream of the final tracksters: an electron candidate takes the
// direction and the charge of its GSF track.

#include <array>
#include <cmath>
#include <memory>
#include <algorithm>
#include <map>
#include <limits>
#include <optional>
#include <span>

#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/propagate_const.h"

#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/HGCalReco/interface/Common.h"
#include "DataFormats/HGCalReco/interface/MtdHostCollection.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/HGCalReco/interface/TICLLayerTile.h"
#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/GsfTrackReco/interface/GsfTrack.h"
#include "DataFormats/Math/interface/deltaR.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/MuonReco/interface/Muon.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "PhysicsTools/ONNXRuntime/interface/ONNXRuntime.h"
#include "RecoParticleFlow/PFProducer/interface/PFMuonAlgo.h"
#include "RecoTICL/Interpretation/interface/AssignmentMaps.h"
#include "RecoTICL/Interpretation/interface/CandidateArbitration.h"
#include "RecoTICL/Interpretation/interface/CandidateTime.h"
#include "RecoTICL/Interpretation/interface/CandidateTracksters.h"
#include "RecoTICL/Interpretation/interface/ChargedHadronEnergy.h"
#include "RecoTICL/Interpretation/interface/HeldAssignment.h"
#include "RecoTICL/Interpretation/interface/ModelFeatures.h"
#include "RecoTICL/Interpretation/interface/MuonKinematics.h"
#include "RecoTICL/Interpretation/interface/TrackImpact.h"
#include "RecoTICL/Interpretation/interface/TypeProbabilities.h"
#include "RecoTICL/Common/interface/TICLUtils.h"
#include "RecoTICL/Common/interface/TrackstersPCA.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/TICLGeomTools.h"

#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"
#include "Geometry/CommonTopologies/interface/GlobalTrackingGeometry.h"
#include "Geometry/HGCalCommonData/interface/HGCalDDDConstants.h"
#include "Geometry/Records/interface/IdealGeometryRecord.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"

using namespace ticl;

// The ONNX models of the arbitration: the neutral share model, and the calibration of the hadronic tracksters that
// charged hadrons share when hadronicTracksterCalibration is set.
struct TICLArbitrationModels {
  std::unique_ptr<cms::Ort::ONNXRuntime> neutralShare;
  std::unique_ptr<cms::Ort::ONNXRuntime> hadronicCalibration;
};

class TICLCandidateArbitrationProducer
    : public edm::stream::EDProducer<edm::GlobalCache<TICLArbitrationModels>, edm::stream::WatchRuns> {
public:
  TICLCandidateArbitrationProducer(const edm::ParameterSet &ps, const TICLArbitrationModels *models);
  static std::unique_ptr<TICLArbitrationModels> initializeGlobalCache(const edm::ParameterSet &ps);
  static void globalEndJob(const TICLArbitrationModels *) {}
  void produce(edm::Event &, const edm::EventSetup &) override;
  void beginRun(edm::Run const &, edm::EventSetup const &) override;
  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

private:
  const edm::EDGetTokenT<std::vector<Trackster>> tracksters_token_;
  const edm::EDGetTokenT<std::vector<int>> trackToTrackster_token_;
  const edm::EDGetTokenT<std::vector<int>> trackMode_token_;
  const edm::EDGetTokenT<std::vector<int>> neutralIdx_token_;
  const edm::EDGetTokenT<std::vector<int>> neutralPdg_token_;
  // The candidate of a track holds the claim trackster of the track.
  const bool attachClaimTracksters_;
  // The energy combination of a track adds the regressed energy of its claim trackster; a track with a claim trackster
  // and no trackster takes their combined energy (useCombinedClaimEnergy with claimDeposit_).
  const bool useClaimTracksterEnergy_;
  const ExpectedDeposit claimDeposit_;
  edm::EDGetTokenT<std::vector<int>> trackToClaimTrackster_token_;
  // One trackster per candidate from the layer clusters of its tracksters (CandidateTracksters.h), put as the
  // trackster product; a candidate without layer clusters holds no trackster, and a neutral one is removed.
  bool buildCandidateTracksters_ = false;
  CandidateTrackstersParameters candidateTrackstersParameters_;
  std::vector<edm::EDGetTokenT<std::vector<Trackster>>> subClusters_tokens_;
  // Moves of layer clusters from HeldAssignmentProducer (layer cluster, kept candidate index) and the signature of
  // the candidates of the moves. The moves are applied to the candidate fractions before the candidate tracksters.
  bool moveHeldLayerClusters_ = false;
  edm::EDGetTokenT<std::vector<int>> movedLayerCluster_token_, moveDestination_token_;
  edm::EDGetTokenT<std::vector<unsigned int>> moveSignature_token_;
  edm::EDGetTokenT<edm::ValueMap<std::pair<float, float>>> layerClustersTime_token_;
  edm::ESGetToken<TICLGeomHost, CaloGeometryRecord> ticlGeomToken_;
  ticlgeom::Tools rhtools_;
  std::array<std::unique_ptr<GeomDet>, 2> frontDisks_;
  const edm::EDGetTokenT<std::vector<reco::Track>> tracks_token_;
  // Without the GSF tracks an electron keeps the track kinematics.
  const bool useGsfTracks_;
  edm::EDGetTokenT<std::vector<reco::GsfTrack>> gsf_tracks_token_;
  edm::EDGetTokenT<MtdHostCollection> inputTimingToken_;
  const bool useMTDTiming_;
  const bool useTimingAverage_;
  const float timingQualityThreshold_;
  // (eta, phi) window between an electron track and its GSF track of the same charge.
  const float delta_tk_gsf_;
  // A trackster with charged candidates gives a neutral residual (neutralResidualEnergy) from its total energy, typed
  // by the trackster species when the interpretation stage gives them.
  const float residualEnergyFloor_;
  const float residualEnergyFraction_;
  // With jetResidualFromRawDeposit_, a trackster with a jet member has the Jet+Track balance (rawDepositBalance with
  // claimDeposit_): its charged candidates keep the track kinematics, and its residual has the floor jetResidualFloor_.
  const bool jetResidualFromRawDeposit_;
  const float jetResidualFloor_;
  // Energy of the unreliable charged hadrons with |eta| in [min, max) from the raw energy of their group: a trackster
  // with a jet member, or a track without a trackster, with the claim tracksters of the tracks
  // (unreliableTrackEnergies).
  const bool correctUnreliableTracks_;
  const UnreliableTrackParameters unreliableTrack_;
  const float unreliableTrackMinAbsEta_;
  const float unreliableTrackMaxAbsEta_;
  // A group that correctUnreliableTracks would correct keeps the track energies when its raw energy plus the raw energy
  // of its nearby neutral tracksters is at least unreliableTrackConfirmFraction_ of the expected deposits. The nearby
  // neutrals then give the energy that balances the deposits (absorbedNeutralFractions). A neutral trackster is nearby
  // when its barycenter is within unreliableTrackNeutralRadius_ [cm] of the HGCAL impact line of a group track, and
  // that track is the nearest charged hadron that a group can hold, with momentum at least
  // unreliableTrackNeutralMinTrackP_.
  const bool confirmUnreliableTracksWithNeutrals_;
  const float unreliableTrackNeutralRadius_;
  const float unreliableTrackConfirmFraction_;
  const float unreliableTrackNeutralMinTrackP_;
  const edm::EDGetTokenT<std::vector<int>> tracksterSpecies_token_;
  const edm::EDGetTokenT<std::vector<float>> tracksterSpeciesProbabilities_token_;
  // Type probabilities of the candidates (TICLCandidate::typeProbabilities): per track (electron, muon, charged
  // hadron) and per neutral (photon, pi0, neutral hadron), from the interpretation stage.
  const edm::EDGetTokenT<std::vector<float>> trackTypeProbabilities_token_;
  const edm::EDGetTokenT<std::vector<float>> neutralSpeciesProbabilities_token_;
  // Energies of the charged candidates: combinedEnergy on an EM trackster, shareTracksterEnergy on a shared trackster
  // (calibratedEnergy with the hadronic calibration model). The scales multiply the track momentum errors.
  const float trackMomentumErrorScale_;
  const float hadronicTrackMomentumErrorScale_;
  const float gsfMomentumErrorScale_;
  const TracksterResolution resolution_;
  const float energyCompatibilityNSigma_;
  // A charged hadron or recovery winner on an EM trackster is an electron only when the trackster energy over the track
  // momentum is above electronMinEOverP_, else a charged pion. 0 disables the test.
  const float electronMinEOverP_;

  // A charged candidate whose track belongs to a muon takes the kinematics of the best muon track (PFMuonAlgo).
  const edm::EDGetTokenT<reco::MuonCollection> muons_token_;
  edm::propagate_const<std::unique_ptr<PFMuonAlgo>> pfmu_;

  // Share of a neutral trackster energy that comes from the particle it represents, from 31 features of the trackster
  // and its surroundings. neutralEnergyScale applies it.
  const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClustersToken_;
  const cms::Ort::ONNXRuntime &neutralShareModel_;
  const cms::Ort::ONNXRuntime *hadronicCalibrationModel_;
  const float neutralMinEnergy_;
  const float neutralShareMinPt_;
  // With photonMinScore_ > 0, a photon or neutral pion candidate at or above photonScoreMinPt_ whose e/gamma
  // supercluster has a score below photonMinScore_, or that has no supercluster, is a neutral hadron.
  const float photonMinScore_;
  const float photonScoreMinPt_;
  edm::EDGetTokenT<std::vector<float>> eGammaScore_token_;
  edm::EDGetTokenT<std::vector<int>> eGammaIndex_token_;
  std::vector<float> neutralEnergyShares(const std::vector<Trackster> &tracksters,
                                         const std::vector<reco::CaloCluster> &layerClusters,
                                         const std::vector<int> &neutralIdx) const;

  // Calibrated energy and error of the hadronic tracksters with charged hadrons, from the calibration model.
  std::map<int, EnergyWithError> calibratedTracksterEnergies(
      const std::vector<Trackster> &tracksters,
      const std::map<int, std::vector<ChargedOnTrackster>> &chargedOnTrackster) const;
  // Sets the energies of the charged hadrons of each trackster (shareTracksterEnergy) and the energy balance of the
  // trackster.
  void combineChargedHadrons(const std::vector<Trackster> &tracksters,
                             const std::map<int, std::vector<ChargedOnTrackster>> &chargedOnTrackster,
                             std::map<int, TracksterEnergyBalance> &balance,
                             std::vector<TICLCandidate> &candidates) const;
  // Energies of unreliableTrackEnergies for the hadrons of a group; empty when no hadron changes.
  std::vector<float> unreliableGroupEnergies(std::span<const ChargedOnTrackster> charged,
                                             float rawEnergy,
                                             const std::vector<TICLCandidate> &candidates) const;
  // Sets the energies on the hadrons and along their tracks on their candidates, and the new momenta in
  // correctedMomentum.
  void setUnreliableGroupEnergies(std::span<ChargedOnTrackster> charged,
                                  const std::vector<float> &energies,
                                  std::vector<TICLCandidate> &candidates,
                                  std::vector<float> &correctedMomentum) const;

  // Neutral residuals (neutralResidualEnergy): typed by the trackster PID or, when tracksterSpecies is not empty, by
  // its species, with the species probabilities.
  void appendNeutralResiduals(const edm::Handle<std::vector<Trackster>> &tracksters_h,
                              const std::map<int, TracksterEnergyBalance> &balance,
                              const std::vector<int> &tracksterSpecies,
                              const std::vector<float> &tracksterSpeciesProbabilities,
                              std::vector<TICLCandidate> &candidates) const;
  // Neutral candidates: each takes the share of its trackster energy that comes from the particle it represents, less
  // the fraction absorbed by a charged hadron (absorbed: per neutral, or empty).
  void appendNeutralCandidates(const edm::Handle<std::vector<Trackster>> &tracksters_h,
                               const std::vector<reco::CaloCluster> &layerClusters,
                               const std::vector<int> &neutralIdx,
                               const std::vector<int> &neutralPdg,
                               const std::vector<float> &neutralSpeciesProbabilities,
                               const std::vector<float> &photonScore,
                               const std::vector<float> &absorbed,
                               std::vector<TICLCandidate> &candidates) const;
  // A charged candidate takes the kinematics of the best muon track when takesMuonKinematics holds. Per candidate:
  // its muon (null: none), the type of its muon track (-1: none) and its energy before the muon kinematics.
  struct CandidateMuons {
    std::vector<reco::MuonRef> muons;
    std::unique_ptr<std::vector<int>> trackType;
    std::unique_ptr<std::vector<float>> energyBeforeMuon;
  };
  CandidateMuons applyMuonKinematics(const edm::Handle<std::vector<reco::Track>> &tracks_h,
                                     const edm::Handle<reco::MuonCollection> &muons_h,
                                     std::vector<TICLCandidate> &candidates);

  const std::string propName_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> bfield_token_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagator_token_;
  const edm::ESGetToken<GlobalTrackingGeometry, GlobalTrackingGeometryRecord> trackingGeometry_token_;
  const edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord> hdc_token_;

  const HGCalDDDConstants *hgcons_;
  edm::ESHandle<MagneticField> bfield_;
  edm::ESHandle<Propagator> propagator_;
  edm::ESHandle<GlobalTrackingGeometry> trackingGeometry_;
};

namespace {
  constexpr unsigned int kNeutralSpecies = modelfeatures::neutralSpecies::kNOutputs;
  // Lowest momentum [GeV] of a corrected unreliable track, so that its candidate keeps a direction.
  constexpr float kUnreliableTrackMinMomentum = 1.f;
  // Type probabilities of a neutral candidate from its species probabilities, in the order of
  // TICLCandidate::ParticleType.
  std::array<float, 8> neutralTypeProbabilities(std::span<const float, kNeutralSpecies> species) {
    using namespace modelfeatures::neutralSpecies;
    std::array<float, 8> p{};
    p[int(ticl::Trackster::ParticleType::photon)] = species[kPhoton];
    p[int(ticl::Trackster::ParticleType::neutral_pion)] = species[kPi0];
    p[int(ticl::Trackster::ParticleType::neutral_hadron)] = species[kNeutralHadron];
    return p;
  }
  // Four-momentum of the given energy and mass along a direction.
  math::XYZTLorentzVector p4Along(const math::XYZVector &dir, float energy, float mass) {
    const float pMag = std::sqrt(std::max(energy * energy - mass * mass, 0.f));
    const auto u = dir.unit();
    return math::XYZTLorentzVector(pMag * u.x(), pMag * u.y(), pMag * u.z(), energy);
  }

  // InputTag of a product instance of the interpretation stage.
  edm::InputTag interpretationTag(const edm::ParameterSet &ps, const char *instance) {
    const auto &tag = ps.getParameter<edm::InputTag>("interpretations");
    return edm::InputTag(tag.label(), instance, tag.process());
  }

  // The final tracksters: the tracksters tag, or the interpretations tag when it is empty.
  edm::InputTag trackstersTag(const edm::ParameterSet &ps) {
    const auto &tag = ps.getParameter<edm::InputTag>("tracksters");
    return tag.label().empty() ? ps.getParameter<edm::InputTag>("interpretations") : tag;
  }

  // Throws when a map of the interpretation stage does not have the expected size or holds a trackster index out of
  // range. With allowNone, -1 is no trackster.
  void checkMap(
      const std::vector<int> &map, std::size_t size, std::size_t nTracksters, bool allowNone, const char *name) {
    if (map.size() != size)
      throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << name << " has " << map.size()
                                         << " entries, expected " << size;
    for (int idx : map)
      if (idx < (allowNone ? -1 : 0) || idx >= static_cast<int>(nTracksters))
        throw cms::Exception("LogicError")
            << "TICLCandidateArbitrationProducer: " << name << " holds the trackster " << idx << " of " << nTracksters;
  }
}  // namespace

std::unique_ptr<TICLArbitrationModels> TICLCandidateArbitrationProducer::initializeGlobalCache(
    const edm::ParameterSet &ps) {
  // One session per model for all the streams, with the session options of the ONNX service.
  auto models = std::make_unique<TICLArbitrationModels>();
  models->neutralShare =
      std::make_unique<cms::Ort::ONNXRuntime>(ps.getParameter<edm::FileInPath>("neutralShareModel").fullPath());
  const auto &calibration = ps.getParameter<std::string>("hadronicTracksterCalibration");
  if (!calibration.empty())
    models->hadronicCalibration = std::make_unique<cms::Ort::ONNXRuntime>(edm::FileInPath(calibration).fullPath());
  return models;
}

TICLCandidateArbitrationProducer::TICLCandidateArbitrationProducer(const edm::ParameterSet &ps,
                                                                   const TICLArbitrationModels *models)
    : tracksters_token_(consumes<std::vector<Trackster>>(trackstersTag(ps))),
      trackToTrackster_token_(consumes<std::vector<int>>(interpretationTag(ps, "trackToTrackster"))),
      trackMode_token_(consumes<std::vector<int>>(interpretationTag(ps, "trackMode"))),
      neutralIdx_token_(consumes<std::vector<int>>(interpretationTag(ps, "neutralIdx"))),
      neutralPdg_token_(consumes<std::vector<int>>(interpretationTag(ps, "neutralPdg"))),
      attachClaimTracksters_(ps.getParameter<bool>("attachClaimTracksters")),
      useClaimTracksterEnergy_(ps.getParameter<bool>("useClaimTracksterEnergy")),
      claimDeposit_{
          static_cast<float>(
              ps.getParameter<edm::ParameterSet>("candidateTracksters").getParameter<double>("expectedDepositResponse")),
          static_cast<float>(
              ps.getParameter<edm::ParameterSet>("candidateTracksters").getParameter<double>("expectedDepositLogSlope")),
          ps.getParameter<float>("claimTracksterMinDepositFraction"),
          std::numeric_limits<float>::max()},
      tracks_token_(consumes<std::vector<reco::Track>>(ps.getParameter<edm::InputTag>("tracks"))),
      useGsfTracks_(ps.getParameter<bool>("useGsfTracks")),
      useMTDTiming_(ps.getParameter<bool>("useMTDTiming")),
      useTimingAverage_(ps.getParameter<bool>("useTimingAverage")),
      timingQualityThreshold_(ps.getParameter<float>("timingQualityThreshold")),
      delta_tk_gsf_(ps.getParameter<float>("delta_tk_gsf")),
      residualEnergyFloor_(ps.getParameter<float>("residualEnergyFloor")),
      residualEnergyFraction_(ps.getParameter<float>("residualEnergyFraction")),
      jetResidualFromRawDeposit_(ps.getParameter<bool>("jetResidualFromRawDeposit")),
      jetResidualFloor_(ps.getParameter<float>("jetResidualFloor")),
      correctUnreliableTracks_(ps.getParameter<bool>("correctUnreliableTracks")),
      unreliableTrack_{ps.getParameter<float>("unreliableTrackMinSigmaP"),
                       ps.getParameter<float>("unreliableTrackMinRelSigmaP"),
                       ps.getParameter<float>("unreliableTrackMaxDepositFraction"),
                       std::hypot(kUnreliableTrackMinMomentum, ticl::mpion)},
      unreliableTrackMinAbsEta_(ps.getParameter<float>("unreliableTrackMinAbsEta")),
      unreliableTrackMaxAbsEta_(ps.getParameter<float>("unreliableTrackMaxAbsEta")),
      confirmUnreliableTracksWithNeutrals_(ps.getParameter<bool>("confirmUnreliableTracksWithNeutrals")),
      unreliableTrackNeutralRadius_(ps.getParameter<float>("unreliableTrackNeutralRadius")),
      unreliableTrackConfirmFraction_(ps.getParameter<float>("unreliableTrackConfirmFraction")),
      unreliableTrackNeutralMinTrackP_(ps.getParameter<float>("unreliableTrackNeutralMinTrackP")),
      tracksterSpecies_token_(consumes<std::vector<int>>(interpretationTag(ps, "tracksterSpecies"))),
      tracksterSpeciesProbabilities_token_(
          consumes<std::vector<float>>(interpretationTag(ps, "tracksterSpeciesProbabilities"))),
      trackTypeProbabilities_token_(consumes<std::vector<float>>(interpretationTag(ps, "trackTypeProbabilities"))),
      neutralSpeciesProbabilities_token_(
          consumes<std::vector<float>>(interpretationTag(ps, "neutralSpeciesProbabilities"))),
      trackMomentumErrorScale_(ps.getParameter<float>("trackMomentumErrorScale")),
      hadronicTrackMomentumErrorScale_(ps.getParameter<float>("hadronicTrackMomentumErrorScale")),
      gsfMomentumErrorScale_(ps.getParameter<float>("gsfMomentumErrorScale")),
      resolution_{ps.getParameter<float>("emTracksterStochastic"),
                  ps.getParameter<float>("emTracksterConstant"),
                  ps.getParameter<float>("hadTracksterStochastic"),
                  ps.getParameter<float>("hadTracksterConstant")},
      energyCompatibilityNSigma_(ps.getParameter<float>("energyCompatibilityNSigma")),
      electronMinEOverP_(ps.getParameter<float>("electronMinEOverP")),
      muons_token_(consumes<reco::MuonCollection>(ps.getParameter<edm::InputTag>("muonSrc"))),
      pfmu_(std::make_unique<PFMuonAlgo>(ps.getParameterSet("pfMuonAlgoParameters"), false)),
      layerClustersToken_(consumes<std::vector<reco::CaloCluster>>(ps.getParameter<edm::InputTag>("layerClusters"))),
      neutralShareModel_(*models->neutralShare),
      hadronicCalibrationModel_(models->hadronicCalibration.get()),
      neutralMinEnergy_(ps.getParameter<float>("neutralMinEnergy")),
      neutralShareMinPt_(ps.getParameter<float>("neutralShareMinPt")),
      photonMinScore_(ps.getParameter<float>("photonMinScore")),
      photonScoreMinPt_(ps.getParameter<float>("photonScoreMinPt")),
      propName_(ps.getParameter<std::string>("propagator")),
      bfield_token_(esConsumes<MagneticField, IdealMagneticFieldRecord, edm::Transition::BeginRun>()),
      propagator_token_(
          esConsumes<Propagator, TrackingComponentsRecord, edm::Transition::BeginRun>(edm::ESInputTag("", propName_))),
      trackingGeometry_token_(
          esConsumes<GlobalTrackingGeometry, GlobalTrackingGeometryRecord, edm::Transition::BeginRun>()),
      hdc_token_(esConsumes<HGCalDDDConstants, IdealGeometryRecord, edm::Transition::BeginRun>(
          edm::ESInputTag("", "HGCalEESensitive"))),
      hgcons_(nullptr) {
  if (useClaimTracksterEnergy_ && !attachClaimTracksters_)
    throw cms::Exception("Configuration") << "useClaimTracksterEnergy requires attachClaimTracksters";
  if (!(claimDeposit_.minFraction >= 0.f))
    throw cms::Exception("Configuration") << "claimTracksterMinDepositFraction must be at least 0";
  if (attachClaimTracksters_)
    trackToClaimTrackster_token_ = consumes<std::vector<int>>(interpretationTag(ps, "trackToClaimTrackster"));
  if (correctUnreliableTracks_ &&
      (!(unreliableTrack_.maxDepositFraction > 0.f && unreliableTrack_.maxDepositFraction <= 1.f) ||
       !(unreliableTrack_.minSigmaP > 0.f) || !(unreliableTrack_.minRelSigmaP >= 0.f) ||
       !(unreliableTrackMinAbsEta_ < unreliableTrackMaxAbsEta_) || !(claimDeposit_.response > 0.f) ||
       !(claimDeposit_.logSlope >= 0.f)))
    throw cms::Exception("Configuration")
        << "correctUnreliableTracks requires 0 < unreliableTrackMaxDepositFraction <= 1, unreliableTrackMinSigmaP > 0, "
           "unreliableTrackMinRelSigmaP >= 0, unreliableTrackMinAbsEta < unreliableTrackMaxAbsEta and an expected "
           "deposit with a positive response and a slope of at least 0";
  if (confirmUnreliableTracksWithNeutrals_ &&
      (!correctUnreliableTracks_ || !(unreliableTrackNeutralRadius_ > 0.f) || !(unreliableTrackConfirmFraction_ > 0.f)))
    throw cms::Exception("Configuration")
        << "confirmUnreliableTracksWithNeutrals requires correctUnreliableTracks, unreliableTrackNeutralRadius > 0 and "
           "unreliableTrackConfirmFraction > 0";
  const auto &candidateTracksters = ps.getParameter<edm::ParameterSet>("candidateTracksters");
  const auto &assignment = candidateTracksters.getParameter<std::string>("assignment");
  if (assignment != "none" && assignment != "nearest" && assignment != "energyShare")
    throw cms::Exception("Configuration") << "candidateTracksters.assignment must be none, nearest or energyShare";
  buildCandidateTracksters_ = assignment != "none";
  if (const auto &moves = ps.getParameter<edm::InputTag>("heldAssignment"); !moves.label().empty()) {
    if (!buildCandidateTracksters_)
      throw cms::Exception("Configuration") << "heldAssignment requires candidateTracksters";
    moveHeldLayerClusters_ = true;
    movedLayerCluster_token_ = consumes(edm::InputTag(moves.label(), "layerCluster", moves.process()));
    moveDestination_token_ = consumes(edm::InputTag(moves.label(), "candidate", moves.process()));
    moveSignature_token_ = consumes(edm::InputTag(moves.label(), "candidateSignature", moves.process()));
  }
  if (buildCandidateTracksters_) {
    candidateTrackstersParameters_ = {
        .nearest = assignment == "nearest",
        .radius0 = static_cast<float>(candidateTracksters.getParameter<double>("radius0")),
        .radiusSlope = static_cast<float>(candidateTracksters.getParameter<double>("radiusSlope")),
        .budgetScale = static_cast<float>(candidateTracksters.getParameter<double>("budgetScale")),
        .deposit = {static_cast<float>(candidateTracksters.getParameter<double>("expectedDepositResponse")),
                    static_cast<float>(candidateTracksters.getParameter<double>("expectedDepositLogSlope")),
                    0.f,
                    1.f},
        .profileLength = static_cast<float>(candidateTracksters.getParameter<double>("profileLength")),
        .wholeFraction = static_cast<float>(candidateTracksters.getParameter<double>("wholeFraction"))};
    if (candidateTrackstersParameters_.profileLength > 0.f && candidateTrackstersParameters_.radius0 <= 0.f)
      throw cms::Exception("Configuration") << "candidateTracksters.profileLength > 0 needs radius0 > 0";
    if (!(candidateTrackstersParameters_.wholeFraction >= 0.f && candidateTrackstersParameters_.wholeFraction <= 1.f))
      throw cms::Exception("Configuration") << "candidateTracksters.wholeFraction must be in [0, 1]";
    if (candidateTrackstersParameters_.wholeFraction > 0.f) {
      const auto &subClusters = candidateTracksters.getParameter<std::vector<edm::InputTag>>("subClusters");
      if (subClusters.empty())
        throw cms::Exception("Configuration") << "candidateTracksters.wholeFraction > 0 needs subClusters";
      for (auto const &tag : subClusters)
        subClusters_tokens_.push_back(consumes<std::vector<Trackster>>(tag));
    }
    layerClustersTime_token_ = consumes<edm::ValueMap<std::pair<float, float>>>(
        candidateTracksters.getParameter<edm::InputTag>("layerClustersTime"));
    ticlGeomToken_ = esConsumes<TICLGeomHost, CaloGeometryRecord, edm::Transition::BeginRun>();
    produces<std::vector<Trackster>>();
  }
  if (useMTDTiming_) {
    inputTimingToken_ = consumes<MtdHostCollection>(ps.getParameter<edm::InputTag>("timingSoA"));
  }
  if (useGsfTracks_) {
    gsf_tracks_token_ = consumes<std::vector<reco::GsfTrack>>(ps.getParameter<edm::InputTag>("gsf_tracks"));
  }
  if (photonMinScore_ > 0.f) {
    if (ps.getParameter<edm::InputTag>("eGammaScore").label().empty() ||
        ps.getParameter<edm::InputTag>("eGammaTracksters").label().empty())
      throw cms::Exception("Configuration")
          << "TICLCandidateArbitrationProducer: photonMinScore > 0 needs eGammaScore and eGammaTracksters";
    eGammaScore_token_ = consumes<std::vector<float>>(ps.getParameter<edm::InputTag>("eGammaScore"));
    const auto &eg = ps.getParameter<edm::InputTag>("eGammaTracksters");
    eGammaIndex_token_ = consumes<std::vector<int>>(edm::InputTag(eg.label(), "interpretationIndex", eg.process()));
  }
  produces<std::vector<TICLCandidate>>();
  // Per candidate: its muon (null when none), the type of the muon track it takes (-1 when none) and its energy before
  // the muon kinematics.
  produces<edm::ValueMap<reco::MuonRef>>("muons");
  produces<std::vector<int>>("muonTrackType");
  produces<std::vector<float>>("energyBeforeMuon");
}

void TICLCandidateArbitrationProducer::beginRun(edm::Run const &, edm::EventSetup const &es) {
  edm::ESHandle<HGCalDDDConstants> hdc = es.getHandle(hdc_token_);
  hgcons_ = hdc.product();
  bfield_ = es.getHandle(bfield_token_);
  propagator_ = es.getHandle(propagator_token_);
  trackingGeometry_ = es.getHandle(trackingGeometry_token_);
  if (buildCandidateTracksters_)
    rhtools_.setGeometry(es.getData(ticlGeomToken_));
  if (buildCandidateTracksters_ || confirmUnreliableTracksWithNeutrals_)
    frontDisks_ = utils::buildHGCalFirstDisks(*hgcons_);
}

std::map<int, EnergyWithError> TICLCandidateArbitrationProducer::calibratedTracksterEnergies(
    const std::vector<Trackster> &tracksters,
    const std::map<int, std::vector<ChargedOnTrackster>> &chargedOnTrackster) const {
  std::map<int, EnergyWithError> calibrated;
  if (hadronicCalibrationModel_ == nullptr)
    return calibrated;
  using modelfeatures::hadronicCalibration::kN;
  std::vector<int> rows;
  std::vector<float> x;
  for (auto const &[tsIdx, charged] : chargedOnTrackster) {
    const auto &ts = tracksters[tsIdx];
    if (!ts.isHadronic() || !(ts.regressed_energy() > 0.f))
      continue;
    const int nJetMembers =
        std::count_if(charged.begin(), charged.end(), [](const ChargedOnTrackster &c) { return c.jetMember; });
    x.resize(x.size() + kN);
    modelfeatures::fillHadronicCalibrationFeatures(
        ts, static_cast<int>(charged.size()), nJetMembers, std::span<float, kN>(x.end() - kN, kN));
    rows.push_back(tsIdx);
  }
  if (rows.empty())
    return calibrated;
  const auto n = static_cast<int64_t>(rows.size());
  cms::Ort::FloatArrays input{std::move(x)};
  const auto output = hadronicCalibrationModel_->run({"input"}, input, {{n, static_cast<int64_t>(kN)}}, {}, n);
  if (output.empty() || output[0].size() != 3 * rows.size())
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: the hadronic calibration gives "
                                       << (output.empty() ? 0 : output[0].size()) << " values for " << rows.size()
                                       << " tracksters";
  for (size_t r = 0; r < rows.size(); ++r)
    calibrated[rows[r]] =
        calibratedEnergy(tracksters[rows[r]].regressed_energy(), std::span<const float, 3>(&output[0][3 * r], 3));
  return calibrated;
}

void TICLCandidateArbitrationProducer::combineChargedHadrons(
    const std::vector<Trackster> &tracksters,
    const std::map<int, std::vector<ChargedOnTrackster>> &chargedOnTrackster,
    std::map<int, TracksterEnergyBalance> &balance,
    std::vector<TICLCandidate> &candidates) const {
  const auto calibrated = calibratedTracksterEnergies(tracksters, chargedOnTrackster);
  for (auto const &[tsIdx, charged] : chargedOnTrackster) {
    if (jetResidualFromRawDeposit_ && std::ranges::any_of(charged, &ChargedOnTrackster::jetMember)) {
      auto &b = balance[tsIdx];
      b = rawDepositBalance(tracksters[tsIdx], charged, claimDeposit_, b.given);
      continue;
    }
    const auto cal = calibrated.find(tsIdx);
    const auto trackster =
        sharedTracksterEnergy(tracksters[tsIdx],
                              cal != calibrated.end() ? std::optional<EnergyWithError>(cal->second) : std::nullopt,
                              charged,
                              resolution_);
    const auto shared = shareTracksterEnergy(charged, trackster, energyCompatibilityNSigma_, ticl::mpion);
    auto &b = balance[tsIdx];
    b.energy = sharedTracksterTotalEnergy(tracksters[tsIdx], charged);
    for (size_t i = 0; i < charged.size(); ++i) {
      auto &cand = candidates[charged[i].candidate];
      if (shared.combined)
        cand.setP4(p4Along(cand.trackPtr()->momentum(), shared.energies[i], ticl::mpion));
      b.given += shared.energies[i];
    }
  }
}

std::vector<float> TICLCandidateArbitrationProducer::neutralEnergyShares(
    const std::vector<Trackster> &tracksters,
    const std::vector<reco::CaloCluster> &layerClusters,
    const std::vector<int> &neutralIdx) const {
  std::vector<float> share(neutralIdx.size(), 1.f);
  if (neutralIdx.empty())
    return share;
  float sideEnergy[2] = {0.f, 0.f};
  for (auto const &ts : tracksters)
    sideEnergy[ts.barycenter().z() > 0.f ? 1 : 0] += ts.raw_energy();
  // Eta-phi tiles of the finite trackster barycenters, one per side, to find the tracksters within kNearDeltaR.
  auto tiles = std::make_unique<std::array<ticl::TICLLayerTile, 2>>();
  std::vector<float> barycenterEta(tracksters.size()), barycenterPhi(tracksters.size());
  for (size_t j = 0; j < tracksters.size(); ++j) {
    const auto &c = tracksters[j].barycenter();
    barycenterEta[j] = c.eta();
    barycenterPhi[j] = c.phi();
    if (std::isfinite(barycenterEta[j]) && std::isfinite(barycenterPhi[j]))
      (*tiles)[c.z() > 0.f ? 1 : 0].fill(barycenterEta[j], barycenterPhi[j], j);
  }
  constexpr float kNearDeltaR = 0.2f;

  using modelfeatures::neutralShare::kN;
  std::vector<float> x(neutralIdx.size() * kN, 0.f);
  for (size_t k = 0; k < neutralIdx.size(); ++k) {
    const int idx = neutralIdx[k];
    const auto &ts = tracksters[idx];
    const float bEta = barycenterEta[idx], bPhi = barycenterPhi[idx];
    const int side = ts.barycenter().z() > 0.f ? 1 : 0;
    float nearEnergy = 0.f;
    int nNear = 0;
    const auto &tile = (*tiles)[side];
    if (std::isfinite(bEta) && std::isfinite(bPhi)) {
      const auto box =
          tile.searchBoxEtaPhi(bEta - kNearDeltaR, bEta + kNearDeltaR, bPhi - kNearDeltaR, bPhi + kNearDeltaR);
      for (int iEta = box[0]; iEta <= box[1]; ++iEta)
        for (int iPhi = box[2]; iPhi <= box[3]; ++iPhi)
          for (const unsigned int j : tile[tile.globalBin(iEta, iPhi % ticl::TileConstants::nPhiBins)]) {
            if (static_cast<int>(j) == idx ||
                reco::deltaR2(barycenterEta[j], barycenterPhi[j], bEta, bPhi) >= kNearDeltaR * kNearDeltaR)
              continue;
            nearEnergy += tracksters[j].raw_energy();
            ++nNear;
          }
    }
    modelfeatures::fillNeutralShareFeatures(
        ts, layerClusters, {nearEnergy, nNear, sideEnergy[side]}, std::span<float, kN>(x.data() + k * kN, kN));
  }

  const int64_t rows = neutralIdx.size();
  cms::Ort::FloatArrays input{std::move(x)};
  auto result = neutralShareModel_.run({"features"}, input, {{rows, static_cast<int64_t>(kN)}}, {}, rows);
  if (result.empty() || result[0].size() != neutralIdx.size())
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: expected " << rows
                                       << " outputs from the neutral share model";
  // A trackster without layer clusters keeps its energy.
  for (size_t k = 0; k < neutralIdx.size(); ++k) {
    if (!std::isfinite(result[0][k]))
      throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: non-finite neutral share";
    share[k] = tracksters[neutralIdx[k]].vertices().empty() ? 1.f : result[0][k];
  }
  return share;
}

void TICLCandidateArbitrationProducer::produce(edm::Event &evt, const edm::EventSetup &es) {
  const auto tracksters_h = evt.getHandle(tracksters_token_);
  const auto &tracksters = *tracksters_h;
  const auto &trackToTrackster = evt.get(trackToTrackster_token_);
  const auto &trackMode = evt.get(trackMode_token_);
  const auto &neutralIdx = evt.get(neutralIdx_token_);
  const auto &neutralPdg = evt.get(neutralPdg_token_);
  const auto tracks_h = evt.getHandle(tracks_token_);
  if (trackMode.size() != tracks_h->size()) {
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: the assignment maps cover "
                                       << trackMode.size() << " tracks but the configured tracks collection has "
                                       << tracks_h->size() << "; the two producers must consume the same tracks.";
  }
  checkMap(trackToTrackster, trackMode.size(), tracksters.size(), true, "trackToTrackster");
  checkMap(neutralIdx, neutralIdx.size(), tracksters.size(), false, "neutralIdx");
  if (neutralPdg.size() != neutralIdx.size())
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << neutralPdg.size()
                                       << " neutral species for " << neutralIdx.size() << " neutrals";
  const std::vector<int> *claimOfTrack = nullptr;
  if (attachClaimTracksters_) {
    claimOfTrack = &evt.get(trackToClaimTrackster_token_);
    checkMap(*claimOfTrack, trackMode.size(), tracksters.size(), true, "trackToClaimTrackster");
  }
  edm::Handle<std::vector<reco::GsfTrack>> gsfTracks_h;
  if (useGsfTracks_)
    gsfTracks_h = evt.getHandle(gsf_tracks_token_);
  MtdHostCollection::ConstView inputTimingView;
  edm::Handle<MtdHostCollection> inputTiming_h;
  if (useMTDTiming_) {
    inputTiming_h = evt.getHandle(inputTimingToken_);
    inputTimingView = inputTiming_h->const_view();
  }

  static const std::vector<reco::GsfTrack> emptyGsf;
  const auto &gsfTracks = useGsfTracks_ ? *gsfTracks_h : emptyGsf;

  // Charged candidates from the per-track assignment maps, in track order, and the energy balance of the tracksters
  // that they hold.
  std::vector<TICLCandidate> candidates;
  std::map<int, TracksterEnergyBalance> balance;
  std::map<int, std::vector<ChargedOnTrackster>> chargedOnTrackster;
  auto claimTracksterOf = [&](size_t iTrack) -> const Trackster * {
    if (!useClaimTracksterEnergy_ || (*claimOfTrack)[iTrack] < 0)
      return nullptr;
    return &tracksters[(*claimOfTrack)[iTrack]];
  };
  auto claimRawEnergy = [&](size_t iTrack) {
    return claimOfTrack != nullptr && (*claimOfTrack)[iTrack] >= 0 ? tracksters[(*claimOfTrack)[iTrack]].raw_energy()
                                                                   : 0.f;
  };
  // Momentum of each corrected unreliable track, by candidate index (-1 or out of range: the track momentum).
  std::vector<float> correctedMomentum;
  // Per neutral trackster (neutralIdx order): the nearest track that a group can hold within
  // unreliableTrackNeutralRadius_ (-1: none), filled at the first confirmation of the event; the absorbed fraction.
  std::vector<int> nearestTrack;
  std::vector<float> absorbedFraction;
  auto fillNearestTracks = [&]() {
    nearestTrack.assign(neutralIdx.size(), -1);
    std::vector<float> nearestDistance(neutralIdx.size(), unreliableTrackNeutralRadius_);
    for (size_t iTrack = 0; iTrack < trackMode.size(); ++iTrack) {
      const auto mode = static_cast<TrackMode>(trackMode[iTrack]);
      const int tsIdx = trackToTrackster[iTrack];
      if ((mode != TrackMode::kChargedHadron && mode != TrackMode::kJetMember && mode != TrackMode::kRecovery) ||
          (tsIdx >= 0 && mode != TrackMode::kJetMember && !tracksters[tsIdx].isHadronic()) ||
          (*tracks_h)[iTrack].p() < unreliableTrackNeutralMinTrackP_)
        continue;
      const auto impact = propagateToHGCalFront((*tracks_h)[iTrack], bfield_.product(), *propagator_, frontDisks_);
      for (size_t k = 0; k < neutralIdx.size(); ++k) {
        float dist;
        if (impactTransverseDistanceBelow(impact, tracksters[neutralIdx[k]].barycenter(), nearestDistance[k], dist)) {
          nearestDistance[k] = dist;
          nearestTrack[k] = static_cast<int>(iTrack);
        }
      }
    }
  };
  // True when the nearby neutrals of the group confirm its track energies; they then absorb the energy that balances
  // the expected deposits.
  auto confirmWithNeutrals = [&](std::span<const ChargedOnTrackster> charged, float rawEnergy) {
    if (nearestTrack.size() != neutralIdx.size())
      fillNearestTracks();
    std::vector<std::pair<float, size_t>> nearby;
    float expected = 0.f;
    for (auto const &c : charged) {
      expected += claimDeposit_(c.energy);
      auto const &track = candidates[c.candidate].trackPtr();
      std::optional<TrackImpact> impact;
      for (size_t k = 0; k < neutralIdx.size(); ++k) {
        if (nearestTrack[k] != static_cast<int>(track.key()))
          continue;
        if (!impact)
          impact = propagateToHGCalFront(*track, bfield_.product(), *propagator_, frontDisks_);
        nearby.emplace_back(impactTransverseDistance(*impact, tracksters[neutralIdx[k]].barycenter()), k);
      }
    }
    std::sort(nearby.begin(), nearby.end());
    std::vector<float> nearbyRaw;
    nearbyRaw.reserve(nearby.size());
    for (auto const &n : nearby)
      nearbyRaw.push_back(tracksters[neutralIdx[n.second]].raw_energy());
    const auto fractions = absorbedNeutralFractions(nearbyRaw, rawEnergy, expected, unreliableTrackConfirmFraction_);
    if (!fractions)
      return false;
    absorbedFraction.resize(neutralIdx.size(), 0.f);
    for (size_t i = 0; i < nearby.size(); ++i)
      absorbedFraction[nearby[i].second] = (*fractions)[i];
    return true;
  };
  // Corrects the unreliable hadrons of a group, unless the nearby neutrals confirm it. True when a hadron changes.
  auto correctUnreliableGroup = [&](std::span<ChargedOnTrackster> charged, float rawEnergy) {
    const auto energies = unreliableGroupEnergies(charged, rawEnergy, candidates);
    if (energies.empty() || (confirmUnreliableTracksWithNeutrals_ && confirmWithNeutrals(charged, rawEnergy)))
      return false;
    setUnreliableGroupEnergies(charged, energies, candidates, correctedMomentum);
    return true;
  };
  // The last candidate, a charged hadron, joins the energy combination of its trackster (combineChargedHadrons), or
  // takes the combined energy with its claim trackster when it has no trackster and useCombinedClaimEnergy allows it.
  auto addToEnergyCombination = [&](size_t iTrack, const reco::Track &tk, int tsIdx, bool jetMember) {
    const float p = tk.p();
    const float sigmaP = hadronicTrackMomentumErrorScale_ * tk.qoverpError() * p * p;
    const Trackster *claim = claimTracksterOf(iTrack);
    if (tsIdx < 0) {
      if (correctUnreliableTracks_) {
        ChargedOnTrackster alone{
            candidates.size() - 1, std::sqrt(p * p + ticl::mpion2), sigmaP * sigmaP, jetMember, 0.f, 0.f};
        if (correctUnreliableGroup(std::span(&alone, 1), claimRawEnergy(iTrack)))
          return;
      }
      if (claim != nullptr) {
        const float energy =
            combinedEnergy(p, sigmaP, ticl::mpion, *claim, resolution_, energyCompatibilityNSigma_).energy;
        if (useCombinedClaimEnergy(energy, ticl::mpion, claim->raw_energy(), p, claimDeposit_))
          candidates.back().setP4(p4Along(tk.momentum(), energy, ticl::mpion));
      }
      return;
    }
    ChargedOnTrackster c{candidates.size() - 1, std::sqrt(p * p + ticl::mpion2), sigmaP * sigmaP, jetMember, 0.f, 0.f};
    if (claim != nullptr) {
      c.claimEnergy = claim->regressed_energy();
      const float sigma = resolution_.error(claim->isHadronic(), c.claimEnergy);
      c.claimVariance = sigma * sigma;
    }
    chargedOnTrackster[tsIdx].push_back(c);
  };
  // A GSF track goes to one electron only.
  std::vector<bool> gsfUsed(gsfTracks.size(), false);
  const auto &probabilitiesOfTracks = evt.get(trackTypeProbabilities_token_);
  if (probabilitiesOfTracks.size() != kTrackTypes * trackMode.size())
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << probabilitiesOfTracks.size()
                                       << " track type probabilities for " << trackMode.size() << " tracks";
  // Type probabilities of a charged candidate, in the order of TICLCandidate::ParticleType.
  auto chargedTypeProbabilities = [&](size_t iTrack) {
    std::array<float, 8> p{};
    const float *t = &probabilitiesOfTracks[kTrackTypes * iTrack];
    p[int(Trackster::ParticleType::electron)] = t[int(TrackType::kElectron)];
    p[int(Trackster::ParticleType::muon)] = t[int(TrackType::kMuon)];
    p[int(Trackster::ParticleType::charged_hadron)] = t[int(TrackType::kChargedHadron)];
    return p;
  };
  for (size_t iTrack = 0; iTrack < trackMode.size(); ++iTrack) {
    const auto mode = static_cast<TrackMode>(trackMode[iTrack]);
    if (mode == TrackMode::kNotSelected)
      continue;
    auto trackPtr = edm::Ptr<reco::Track>(tracks_h, iTrack);
    auto const &tk = *trackPtr;
    const int tsIdx = trackToTrackster[iTrack];
    edm::Ptr<Trackster> tracksterPtr;
    if (tsIdx >= 0)
      tracksterPtr = edm::Ptr<Trackster>(tracksters_h, tsIdx);

    if (mode == TrackMode::kMuon) {
      // Muon: energy from the track momentum.
      TICLCandidate cand(trackPtr, tracksterPtr);
      cand.setPdgId(-13 * tk.charge());
      math::PtEtaPhiMLorentzVector p4Polar(tk.pt(), tk.eta(), tk.phi(), ticl::mmuon);
      cand.setP4(p4Polar);
      cand.setTypeProbabilities(chargedTypeProbabilities(iTrack));
      candidates.push_back(cand);
    } else if (mode == TrackMode::kElectron) {
      // Electron: the trackster energy along the direction of the GSF track.
      TICLCandidate cand(trackPtr, tracksterPtr);
      const int bestGsf = tracksterPtr.isNonnull() ? matchGsfTrack(tk, gsfTracks, gsfUsed, delta_tk_gsf_) : -1;
      if (bestGsf >= 0) {
        gsfUsed[bestGsf] = true;
        const auto &gsf = gsfTracks[bestGsf];
        cand.addGsfTrackPtr(edm::Ptr<reco::GsfTrack>(gsfTracks_h, bestGsf));
        cand.setPdgId(-11 * gsf.charge());
        cand.setCharge(gsf.charge());
        // The GSF mode momentum combined with the trackster energy, or the trackster energy when they disagree.
        const float p = gsf.pMode();
        const auto combined = combinedEnergy(p,
                                             gsfMomentumErrorScale_ * gsf.qoverpModeError() * p * p,
                                             0.f,
                                             *tracksterPtr,
                                             resolution_,
                                             energyCompatibilityNSigma_);
        cand.setP4(
            p4Along(gsf.momentum(), combined.compatible ? combined.energy : tracksterPtr->regressed_energy(), 0.f));
      } else {
        // No GSF track: the constructor sets the kinematics from the track and the trackster.
        cand.setPdgId(-11 * tk.charge());
      }
      cand.setTypeProbabilities(chargedTypeProbabilities(iTrack));
      candidates.push_back(cand);
    } else if (mode == TrackMode::kJetMember) {
      // Jet member: a charged candidate from the track alone. The shared trackster goes to the neutral residual.
      edm::Ptr<Trackster> noTrackster;
      TICLCandidate cand(trackPtr, noTrackster);
      cand.setTypeProbabilities(chargedTypeProbabilities(iTrack));
      candidates.push_back(cand);
      addToEnergyCombination(iTrack, tk, tsIdx, true);
    } else if (tracksterPtr.isNonnull() && !tracksterPtr->isHadronic()) {
      // Charged hadron or recovery on an EM trackster: an electron when E/p passes electronMinEOverP_, else a charged
      // pion, with the combined energy along the track. An incompatible trackster can give a neutral residual.
      TICLCandidate cand(trackPtr, tracksterPtr);
      const float p = tk.p();
      const bool electron = electronMinEOverP_ <= 0.f || tracksterPtr->regressed_energy() > electronMinEOverP_ * p;
      const float mass = electron ? 0.f : ticl::mpion;
      if (!electron)
        cand.setPdgId(211 * tk.charge());
      const auto combined = combinedEnergy(p,
                                           trackMomentumErrorScale_ * tk.qoverpError() * p * p,
                                           mass,
                                           *tracksterPtr,
                                           resolution_,
                                           energyCompatibilityNSigma_);
      cand.setP4(p4Along(tk.momentum(), combined.energy, mass));
      cand.setTypeProbabilities(chargedTypeProbabilities(iTrack));
      candidates.push_back(cand);
      auto &b = balance[tsIdx];
      b.energy = tracksterPtr->regressed_energy();
      b.given += combined.compatible ? tracksterPtr->regressed_energy() : combined.energy;
    } else {
      // Charged hadron or recovery on a hadronic trackster or with no trackster: kinematics from the track, then the
      // energy shared with the trackster (combineChargedHadrons).
      TICLCandidate cand(trackPtr, tracksterPtr);
      math::PtEtaPhiMLorentzVector p4Polar(tk.pt(), tk.eta(), tk.phi(), ticl::mpion);
      cand.setP4(p4Polar);
      cand.setTypeProbabilities(chargedTypeProbabilities(iTrack));
      candidates.push_back(cand);
      addToEnergyCombination(iTrack, tk, tsIdx, false);
    }
  }
  if (correctUnreliableTracks_ && jetResidualFromRawDeposit_) {
    for (auto &[tsIdx, charged] : chargedOnTrackster) {
      if (std::ranges::none_of(charged, &ChargedOnTrackster::jetMember))
        continue;
      float rawEnergy = tracksters[tsIdx].raw_energy();
      for (auto const &c : charged)
        rawEnergy += claimRawEnergy(candidates[c.candidate].trackPtr().key());
      correctUnreliableGroup(charged, rawEnergy);
    }
  }
  combineChargedHadrons(tracksters, chargedOnTrackster, balance, candidates);
  // Empty when the interpretation stage runs without tracksterSpeciesForTracks.
  const auto &tracksterSpecies = evt.get(tracksterSpecies_token_);
  const auto &tracksterSpeciesProbabilities = evt.get(tracksterSpeciesProbabilities_token_);
  if (!tracksterSpecies.empty() && (tracksterSpecies.size() != tracksters.size() ||
                                    tracksterSpeciesProbabilities.size() != kNeutralSpecies * tracksters.size()))
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << tracksterSpecies.size()
                                       << " trackster species and " << tracksterSpeciesProbabilities.size()
                                       << " species probabilities for " << tracksters.size() << " tracksters";
  appendNeutralResiduals(tracksters_h, balance, tracksterSpecies, tracksterSpeciesProbabilities, candidates);
  // Supercluster score of each final trackster (-1: none), for the type of the photon candidates.
  std::vector<float> photonScore;
  if (photonMinScore_ > 0.f) {
    const auto &eGammaScore = evt.get(eGammaScore_token_);
    const auto &eGammaIndex = evt.get(eGammaIndex_token_);
    if (eGammaScore.size() != eGammaIndex.size())
      throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << eGammaScore.size()
                                         << " supercluster scores for " << eGammaIndex.size() << " e/gamma tracksters";
    photonScore.assign(tracksters.size(), -1.f);
    for (size_t k = 0; k < eGammaIndex.size(); ++k)
      if (eGammaIndex[k] >= 0 && eGammaIndex[k] < static_cast<int>(photonScore.size()))
        photonScore[eGammaIndex[k]] = eGammaScore[k];
  }
  appendNeutralCandidates(tracksters_h,
                          evt.get(layerClustersToken_),
                          neutralIdx,
                          neutralPdg,
                          evt.get(neutralSpeciesProbabilities_token_),
                          photonScore,
                          absorbedFraction,
                          candidates);
  ticl::assignTimeToCandidates(candidates,
                               inputTimingView,
                               {.useMTDTiming = useMTDTiming_,
                                .useTimingAverage = useTimingAverage_,
                                .timingQualityThreshold = timingQualityThreshold_},
                               bfield_.product(),
                               *propagator_,
                               *trackingGeometry_,
                               *hgcons_);
  // The muon rule runs once, on the tracksters of the arbitration, before the claim attachment and the candidate
  // tracksters; pfTICL copies its decisions (muonsFromCandidates).
  auto muons = applyMuonKinematics(tracks_h, evt.getHandle(muons_token_), candidates);
  if (attachClaimTracksters_) {
    for (auto &cand : candidates) {
      const auto track = cand.trackPtr();
      if (track.isNull() || (*claimOfTrack)[track.key()] < 0)
        continue;
      // The candidate keeps the time of assignTimeToCandidates.
      cand.appendTrackster(edm::Ptr<Trackster>(tracksters_h, (*claimOfTrack)[track.key()]));
    }
  }
  // A fully absorbed neutral trackster goes to the candidate of the track that absorbs it.
  for (size_t k = 0; k < absorbedFraction.size(); ++k) {
    if (absorbedFraction[k] < 1.f)
      continue;
    for (auto &cand : candidates)
      if (cand.trackPtr().isNonnull() && static_cast<int>(cand.trackPtr().key()) == nearestTrack[k]) {
        cand.appendTrackster(edm::Ptr<Trackster>(tracksters_h, neutralIdx[k]));
        break;
      }
  }
  if (buildCandidateTracksters_) {
    std::vector<std::optional<TrackImpact>> impacts(candidates.size());
    auto impactOf = [&](unsigned int c) -> const TrackImpact & {
      if (!impacts[c])
        impacts[c] = propagateToHGCalFront(*candidates[c].trackPtr(), bfield_.product(), *propagator_, frontDisks_);
      return *impacts[c];
    };
    auto const &layerClusters = evt.get(layerClustersToken_);
    // The trackster of subClusters that holds each layer cluster (-1: none).
    std::vector<int> subClusterOf;
    if (!subClusters_tokens_.empty()) {
      subClusterOf.assign(layerClusters.size(), -1);
      int nSubClusters = 0;
      for (auto const &token : subClusters_tokens_)
        for (auto const &ts : evt.get(token)) {
          for (auto v : ts.vertices()) {
            if (v >= subClusterOf.size())
              throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: a trackster of subClusters "
                                                 << "holds the layer cluster " << v << " of " << subClusterOf.size();
            subClusterOf[v] = nSubClusters;
          }
          ++nSubClusters;
        }
    }
    auto fractions = candidateLayerClusterFractions(candidates,
                                                    tracksters_h.id(),
                                                    tracksters,
                                                    trackToTrackster,
                                                    trackMode,
                                                    layerClusters,
                                                    impactOf,
                                                    candidateTrackstersParameters_,
                                                    correctedMomentum,
                                                    subClusterOf);
    if (moveHeldLayerClusters_) {
      std::vector<int> trackKey;
      trackKey.reserve(candidates.size());
      for (auto const &candidate : candidates)
        trackKey.push_back(candidate.trackPtr().isNonnull() ? static_cast<int>(candidate.trackPtr().key()) : -1);
      heldAssignment::applyMoves(fractions,
                                 trackKey,
                                 evt.get(movedLayerCluster_token_),
                                 evt.get(moveDestination_token_),
                                 evt.get(moveSignature_token_),
                                 layerClusters.size());
    }
    std::vector<int> candidateIndex;
    auto candidateTracksters =
        std::make_unique<std::vector<Trackster>>(tracksterOfFractions(fractions, candidateIndex));
    assignPCAtoTracksters(*candidateTracksters,
                          layerClusters,
                          evt.get(layerClustersTime_token_),
                          rhtools_.getPositionLayer(rhtools_.lastLayerEE()).z(),
                          rhtools_,
                          true);
    // The PID, the regressed energy and the track indices of the source tracksters of each candidate.
    for (unsigned int i = 0; i < candidateIndex.size(); ++i) {
      std::vector<const Trackster *> sources;
      for (auto t :
           candidateSourceTracksters(candidates[candidateIndex[i]], tracksters_h.id(), trackToTrackster, trackMode))
        sources.push_back(&tracksters[t]);
      copySourceProperties((*candidateTracksters)[i], sources);
    }
    std::vector<float> rawEnergies;
    rawEnergies.reserve(candidateTracksters->size());
    for (auto const &ts : *candidateTracksters)
      rawEnergies.push_back(ts.raw_energy());
    const auto candidateTracksters_h = evt.put(std::move(candidateTracksters));
    setCandidateTracksters(candidates, candidateIndex, rawEnergies, [&](std::size_t i) {
      return edm::Ptr<Trackster>(candidateTracksters_h, i);
    });
    // A neutral residual without layer clusters is not produced: every candidate holds a track or a trackster.
    const auto kept = removeEmptyCandidates(candidates);
    CandidateMuons keptMuons{{}, std::make_unique<std::vector<int>>(), std::make_unique<std::vector<float>>()};
    for (auto i : kept) {
      keptMuons.muons.push_back(muons.muons[i]);
      keptMuons.trackType->push_back((*muons.trackType)[i]);
      keptMuons.energyBeforeMuon->push_back((*muons.energyBeforeMuon)[i]);
    }
    muons = std::move(keptMuons);
  }

  const auto candidates_h = evt.put(std::make_unique<std::vector<TICLCandidate>>(std::move(candidates)));
  auto muonMap = std::make_unique<edm::ValueMap<reco::MuonRef>>();
  edm::ValueMap<reco::MuonRef>::Filler filler(*muonMap);
  filler.insert(candidates_h, muons.muons.begin(), muons.muons.end());
  filler.fill();
  evt.put(std::move(muonMap), "muons");
  evt.put(std::move(muons.trackType), "muonTrackType");
  evt.put(std::move(muons.energyBeforeMuon), "energyBeforeMuon");
}

std::vector<float> TICLCandidateArbitrationProducer::unreliableGroupEnergies(
    std::span<const ChargedOnTrackster> charged, float rawEnergy, const std::vector<TICLCandidate> &candidates) const {
  std::vector<bool> eligible;
  eligible.reserve(charged.size());
  for (auto const &c : charged) {
    const float absEta = std::abs(candidates[c.candidate].trackPtr()->eta());
    eligible.push_back(absEta >= unreliableTrackMinAbsEta_ && absEta < unreliableTrackMaxAbsEta_);
  }
  auto energies = unreliableTrackEnergies(charged, eligible, rawEnergy, claimDeposit_, unreliableTrack_);
  for (std::size_t i = 0; i < charged.size(); ++i)
    if (energies[i] != charged[i].energy)
      return energies;
  return {};
}

void TICLCandidateArbitrationProducer::setUnreliableGroupEnergies(std::span<ChargedOnTrackster> charged,
                                                                  const std::vector<float> &energies,
                                                                  std::vector<TICLCandidate> &candidates,
                                                                  std::vector<float> &correctedMomentum) const {
  for (std::size_t i = 0; i < charged.size(); ++i) {
    if (energies[i] == charged[i].energy)
      continue;
    charged[i].energy = energies[i];
    auto &cand = candidates[charged[i].candidate];
    cand.setP4(p4Along(cand.trackPtr()->momentum(), energies[i], ticl::mpion));
    if (correctedMomentum.size() <= charged[i].candidate)
      correctedMomentum.resize(charged[i].candidate + 1, -1.f);
    correctedMomentum[charged[i].candidate] = cand.p();
  }
}

void TICLCandidateArbitrationProducer::appendNeutralResiduals(const edm::Handle<std::vector<Trackster>> &tracksters_h,
                                                              const std::map<int, TracksterEnergyBalance> &balance,
                                                              const std::vector<int> &tracksterSpecies,
                                                              const std::vector<float> &tracksterSpeciesProbabilities,
                                                              std::vector<TICLCandidate> &candidates) const {
  for (auto const &[tsIdx, b] : balance) {
    const auto residual = b.rawScale ? neutralResidualEnergy(b, jetResidualFloor_, 0.f)
                                     : neutralResidualEnergy(b, residualEnergyFloor_, residualEnergyFraction_);
    if (!residual)
      continue;
    edm::Ptr<Trackster> tracksterPtr(tracksters_h, tsIdx);
    edm::Ptr<reco::Track> noTrack;
    TICLCandidate cand(noTrack, tracksterPtr);
    if (!tracksterSpecies.empty() && tracksterSpecies[tsIdx] != 0) {
      cand.setPdgId(tracksterSpecies[tsIdx]);
      cand.setTypeProbabilities(neutralTypeProbabilities(std::span<const float>(tracksterSpeciesProbabilities)
                                                             .subspan(kNeutralSpecies * tsIdx)
                                                             .first<kNeutralSpecies>()));
    }
    const auto dir = tracksterPtr->barycenter().unit();
    math::XYZTLorentzVector p4(*residual * dir.x(), *residual * dir.y(), *residual * dir.z(), *residual);
    cand.setP4(p4);
    candidates.push_back(cand);
  }
}

void TICLCandidateArbitrationProducer::appendNeutralCandidates(const edm::Handle<std::vector<Trackster>> &tracksters_h,
                                                               const std::vector<reco::CaloCluster> &layerClusters,
                                                               const std::vector<int> &neutralIdx,
                                                               const std::vector<int> &neutralPdg,
                                                               const std::vector<float> &neutralSpeciesProbabilities,
                                                               const std::vector<float> &photonScore,
                                                               const std::vector<float> &absorbed,
                                                               std::vector<TICLCandidate> &candidates) const {
  if (neutralSpeciesProbabilities.size() != kNeutralSpecies * neutralIdx.size())
    throw cms::Exception("LogicError") << "TICLCandidateArbitrationProducer: " << neutralSpeciesProbabilities.size()
                                       << " neutral species probabilities for " << neutralIdx.size() << " neutrals";
  const auto neutralShare = neutralEnergyShares(*tracksters_h, layerClusters, neutralIdx);
  for (size_t k = 0; k < neutralIdx.size(); ++k) {
    edm::Ptr<Trackster> tracksterPtr(tracksters_h, neutralIdx[k]);
    edm::Ptr<reco::Track> trackPtr;
    TICLCandidate cand(trackPtr, tracksterPtr);
    auto scale = neutralEnergyScale(cand.energy(), cand.pt(), neutralShare[k], neutralShareMinPt_, neutralMinEnergy_);
    if (!scale)
      continue;
    if (!absorbed.empty() && absorbed[k] > 0.f) {
      if (absorbed[k] >= 1.f || cand.energy() * *scale * (1.f - absorbed[k]) < neutralMinEnergy_)
        continue;
      *scale *= 1.f - absorbed[k];
    }
    cand.setP4(cand.p4() * *scale);
    if (neutralPdg[k] != 0)
      cand.setPdgId(neutralPdg[k]);
    cand.setTypeProbabilities(neutralTypeProbabilities(
        std::span<const float>(neutralSpeciesProbabilities).subspan(kNeutralSpecies * k).first<kNeutralSpecies>()));
    const int absPdg = std::abs(cand.pdgId());
    if (!photonScore.empty() && (absPdg == 22 || absPdg == 111) && cand.pt() >= photonScoreMinPt_ &&
        photonScore[neutralIdx[k]] < photonMinScore_)
      cand.setPdgId(130);
    candidates.push_back(cand);
  }
}

TICLCandidateArbitrationProducer::CandidateMuons TICLCandidateArbitrationProducer::applyMuonKinematics(
    const edm::Handle<std::vector<reco::Track>> &tracks_h,
    const edm::Handle<reco::MuonCollection> &muons_h,
    std::vector<TICLCandidate> &candidates) {
  CandidateMuons muons{std::vector<reco::MuonRef>(candidates.size()),
                       std::make_unique<std::vector<int>>(candidates.size(), -1),
                       std::make_unique<std::vector<float>>()};
  muons.energyBeforeMuon->reserve(candidates.size());
  for (auto const &cand : candidates)
    muons.energyBeforeMuon->push_back(cand.energy());
  const auto muonOf = muonOfTrack(tracks_h, *muons_h);
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto &cand = candidates[i];
    if (cand.charge() == 0 || cand.trackPtr().isNull())
      continue;
    const reco::TrackRef trackRef(tracks_h, cand.trackPtr().key());
    const int muId = muonOf[cand.trackPtr().key()];
    if (muId < 0)
      continue;
    const reco::MuonRef muonRef(muons_h, muId);
    const bool muonCandidate = std::abs(cand.pdgId()) == 13;
    if (!takesMuonKinematics(muonRef, muonCandidate, !cand.tracksters().empty()))
      continue;
    reco::PFCandidate pf(cand.charge(), cand.p4(), muonCandidate ? reco::PFCandidate::mu : reco::PFCandidate::h);
    pf.setTrackRef(trackRef);
    if (!pfmu_->reconstructMuon(pf, muonRef, muonCandidate))
      continue;
    cand.setP4(pf.p4());
    cand.setCharge(pf.charge());
    cand.setPdgId(-13 * pf.charge());
    cand.setVertex(pf.vertex());
    muons.muons[i] = muonRef;
    (*muons.trackType)[i] = pf.bestMuonTrackType();
  }
  return muons;
}

void TICLCandidateArbitrationProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("interpretations", edm::InputTag("ticlTracksterInterpretations"))
      ->setComment("Final tracksters and assignment maps of TICLInterpretationProducer.");
  desc.add<edm::InputTag>("tracksters", edm::InputTag())
      ->setComment("Final tracksters when they are not the interpretations product, e.g. with a deferred regression.");
  desc.add<edm::InputTag>("tracks", edm::InputTag("generalTracks"));
  desc.add<edm::InputTag>("heldAssignment", edm::InputTag(""))
      ->setComment(
          "Moves of held layer clusters of HeldAssignmentProducer, applied to the candidate fractions before the "
          "candidate tracksters. The moves must come from the candidates of a copy of this module without "
          "moves: the module throws when the candidates differ. Empty: off.");
  edm::ParameterSetDescription candidateTracksters;
  candidateTracksters.add<std::string>("assignment", "nearest")
      ->setComment("none, nearest (a shared layer cluster goes to one candidate) or energyShare.");
  candidateTracksters.add<double>("radius0", 3.)->setComment("Track radius [cm] at the HGCAL front.");
  candidateTracksters.add<double>("radiusSlope", 0.05)->setComment("Growth of the track radius per cm of depth.");
  candidateTracksters.add<double>("budgetScale", 1.3)
      ->setComment(
          "A charged hadron takes shared layer clusters up to this times its expected raw deposit; 0: no limit.");
  candidateTracksters.add<double>("profileLength", 0.)
      ->setComment(
          "Transverse length [cm] at the HGCAL front of the shower profile. The track with the smallest distance over "
          "length minus ln(expected deposit [GeV], at least 0.1) takes a layer cluster first. 0: the nearest track "
          "takes it first.");
  candidateTracksters.add<double>("wholeFraction", 0.)
      ->setComment(
          "A trackster of subClusters goes whole to a track that is the nearest one for at least this fraction of its "
          "energy. 0: off.");
  candidateTracksters.add<std::vector<edm::InputTag>>("subClusters", {edm::InputTag("ticlTrackstersCLUEstering")})
      ->setComment("Trackster collections of wholeFraction.");
  candidateTracksters.add<double>("expectedDepositResponse", 0.67)
      ->setComment("Expected raw deposit (response + logSlope ln p) p of a charged hadron.");
  candidateTracksters.add<double>("expectedDepositLogSlope", 0.04);
  candidateTracksters.add<edm::InputTag>("layerClustersTime",
                                         edm::InputTag("hgcalMergeLayerClusters", "timeLayerCluster"));
  desc.add<edm::ParameterSetDescription>("candidateTracksters", candidateTracksters)
      ->setComment(
          "One trackster per candidate, after the energy, the time and the muon kinematics of the candidates. A "
          "candidate without layer clusters holds no trackster; a neutral one is not produced.");
  desc.add<bool>("attachClaimTracksters", true)
      ->setComment("The candidate of a track holds the claim trackster of the track, after the energy and the time.");
  desc.add<bool>("useClaimTracksterEnergy", false)
      ->setComment(
          "The energy combination of a charged hadron or a jet member adds the regressed energy of the claim trackster "
          "of its track to the trackster energy. A track with a claim trackster and no trackster takes the combined "
          "energy of the two (claimTracksterMinDepositFraction). Requires attachClaimTracksters.");
  desc.add<float>("claimTracksterMinDepositFraction", 0.2f)
      ->setComment(
          "With useClaimTracksterEnergy, a track with no trackster takes the combined energy only when the raw energy "
          "of its claim trackster is at least this fraction of the expected raw deposit of the track "
          "(candidateTracksters).");
  desc.add<bool>("useGsfTracks", true)->setComment("Give the electrons the direction and the charge of the GSF track.");
  desc.add<edm::InputTag>("gsf_tracks", edm::InputTag("electronGsfTracks"));
  desc.add<edm::InputTag>("timingSoA", edm::InputTag("mtdSoA"));
  desc.add<bool>("useMTDTiming", true);
  desc.add<bool>("useTimingAverage", true);
  desc.add<float>("timingQualityThreshold", 0.5f);
  desc.add<float>("delta_tk_gsf", 0.05f)
      ->setComment("(eta,phi) window between an electron track and its GSF track of the same charge.");
  desc.add<float>("residualEnergyFloor", 2.0f)->setComment("Min energy [GeV] of a neutral residual.");
  desc.add<float>("residualEnergyFraction", 0.1f)
      ->setComment("Min energy of a neutral residual as a fraction of the total energy of its trackster.");
  desc.add<bool>("jetResidualFromRawDeposit", false)
      ->setComment(
          "A trackster with a jet member gives a neutral residual of its raw energy minus the expected raw deposits "
          "(candidateTracksters) of its tracks, and its charged candidates keep the track kinematics.");
  desc.add<float>("jetResidualFloor", 1.f)
      ->setComment("Min energy [GeV] of a jetResidualFromRawDeposit residual, with no fraction test.");
  desc.add<bool>("correctUnreliableTracks", false)
      ->setComment(
          "An unreliable charged hadron in a group whose raw energy is below unreliableTrackMaxDepositFraction of the "
          "expected raw deposits (candidateTracksters) of its tracks takes the energy that balances them. A group is a "
          "trackster with a jet member (with jetResidualFromRawDeposit) or a track without a trackster, with the claim "
          "tracksters of its tracks.");
  desc.add<float>("unreliableTrackMinSigmaP", 100.f)
      ->setComment("Min momentum error [GeV] of an unreliable track (hadronicTrackMomentumErrorScale applies).");
  desc.add<float>("unreliableTrackMinRelSigmaP", 0.15f)
      ->setComment("Min momentum error over energy of an unreliable track.");
  desc.add<float>("unreliableTrackMaxDepositFraction", 0.5f)
      ->setComment("Max raw energy of a group over the expected raw deposits of its tracks for a correction.");
  desc.add<float>("unreliableTrackMinAbsEta", 1.6f)->setComment("Min |eta| of an unreliable track.");
  desc.add<float>("unreliableTrackMaxAbsEta", 2.8f)->setComment("Max |eta| of an unreliable track (excluded).");
  desc.add<bool>("confirmUnreliableTracksWithNeutrals", false)
      ->setComment(
          "With correctUnreliableTracks, a group to correct keeps the track energies when its raw energy plus the "
          "raw energy of its nearby neutral tracksters is at least unreliableTrackConfirmFraction of the expected "
          "deposits. The nearby neutrals, nearest first, then lose the energy up to the expected deposits.");
  desc.add<float>("unreliableTrackNeutralRadius", 10.f)
      ->setComment(
          "A neutral trackster is near a group track when its barycenter is within this distance [cm] of the HGCAL "
          "impact line of the track, and no other track that a group can hold is nearer.");
  desc.add<float>("unreliableTrackConfirmFraction", 0.7f)
      ->setComment("Min raw energy of a group with its nearby neutrals over the expected deposits of its tracks.");
  desc.add<float>("unreliableTrackNeutralMinTrackP", 5.f)
      ->setComment("Min momentum [GeV] of a track that can have nearby neutral tracksters.");
  desc.add<float>("trackMomentumErrorScale", 2.0f)->setComment("Scale of the track momentum error.");
  desc.add<float>("hadronicTrackMomentumErrorScale", 1.0f)
      ->setComment("Scale of the track momentum error of the charged hadrons that share a trackster.");
  desc.add<float>("gsfMomentumErrorScale", 3.8f)->setComment("Scale of the GSF mode momentum error.");
  desc.add<float>("emTracksterStochastic", 0.30f)->setComment("Stochastic term of the EM trackster resolution.");
  desc.add<float>("emTracksterConstant", 0.22f)->setComment("Constant term of the EM trackster resolution.");
  desc.add<float>("hadTracksterStochastic", 2.32f)->setComment("Stochastic term of the hadronic trackster resolution.");
  desc.add<float>("hadTracksterConstant", 0.0f)->setComment("Constant term of the hadronic trackster resolution.");
  desc.add<std::string>("hadronicTracksterCalibration",
                        "RecoTICL/Interpretation/data/chargedEnergy/hadronicTracksterCalibration_v1.onnx")
      ->setComment(
          "FileInPath of the ONNX calibration of the hadronic tracksters that charged hadrons share (16, 50 and 84% "
          "quantiles of the true energy over the regressed energy); empty: the regressed energy and the hadronic "
          "resolution terms.");
  desc.add<float>("energyCompatibilityNSigma", 3.0f)
      ->setComment("Track and trackster energies agree within this number of combined errors.");
  desc.add<float>("electronMinEOverP", 0.7f)
      ->setComment(
          "A charged hadron or recovery winner on an EM trackster is an electron only above this trackster energy over "
          "track momentum, else a charged pion. 0 disables the test.");
  desc.add<edm::FileInPath>("neutralShareModel",
                            edm::FileInPath("RecoTICL/Interpretation/data/neutralEnergy/neutralShare_mlp_v2.onnx"))
      ->setComment("ONNX model of the share of a neutral trackster energy that comes from the particle it represents.");
  desc.add<float>("neutralMinEnergy", 1.f)
      ->setComment("Neutral candidates below this corrected energy are not produced.");
  desc.add<float>("neutralShareMinPt", 10.f)
      ->setComment("A neutral candidate at or above this pT (GeV) keeps the trackster energy. 0 disables the test.");
  desc.add<float>("photonMinScore", 0.f)
      ->setComment(
          "Min score of the e/gamma supercluster of a photon or neutral pion candidate at or above photonScoreMinPt; "
          "below it (or without a supercluster) the candidate is a neutral hadron. 0: no test.");
  desc.add<float>("photonScoreMinPt", 10.f)
      ->setComment("Min pT [GeV] of the photon candidates that photonMinScore tests.");
  desc.add<edm::InputTag>("eGammaScore", edm::InputTag(""))
      ->setComment(
          "Score of the supercluster of each e/gamma trackster (ticlEGammaSuperClusters:tracksterScore), with "
          "photonMinScore > 0.");
  desc.add<edm::InputTag>("eGammaTracksters", edm::InputTag(""))
      ->setComment(
          "E/gamma tracksters of the score: their interpretationIndex product gives the final trackster of each, with "
          "photonMinScore > 0.");
  desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"))
      ->setComment("Layer clusters of the tracksters, read for the neutral energy share.");
  desc.add<edm::InputTag>("muonSrc", edm::InputTag("muons1stStep"));
  edm::ParameterSetDescription pfMuonAlgoDesc;
  PFMuonAlgo::fillPSetDescription(pfMuonAlgoDesc);
  desc.add<edm::ParameterSetDescription>("pfMuonAlgoParameters", pfMuonAlgoDesc);
  desc.add<std::string>("propagator", "PropagatorWithMaterial");
  descriptions.add("ticlCandidateArbitrationProducer", desc);
}

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(TICLCandidateArbitrationProducer);
