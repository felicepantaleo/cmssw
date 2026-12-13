# Original Author: Felice Pantaleo, CERN, felice.pantaleo@cern.ch
"""Standard TICL iteration and singleton presets, and the v5 and v6 configurations.

The algorithm parameter sets here are transcribed verbatim from the baseline
``RecoTICL`` cff files (``CLUE3DHighStep_cff``, ``PRbyRecovery_cff``,
``superclustering_cff``, ``iterativeTICL_cff``).  pyTICL clones the same ``_cfi``
defaults and re-applies these overrides, so the generated config reproduces the
baseline byte-for-byte.  The *plumbing* (filtered_mask, seeding_regions,
tracksters_collections, masks, ticlCandidateSrc, iteration_label, itername) is
deliberately NOT encoded here -- it is computed by the assembler from the
iteration graph and checked by the validator.
"""

import FWCore.ParameterSet.Config as cms

from RecoTICL.Configuration.model import TICLConfig, Global


# --------------------------------------------------------------------------- #
# Inference parameter sets (pattern-recognition stage)
# --------------------------------------------------------------------------- #

_CLUE3DHIGH_CNN = cms.PSet(
    algo_verbosity=cms.int32(0),
    type=cms.string("TracksterInferenceByCNN"),
    onnxModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/CNN/patternrecognition/id_v0.onnx"),
    inputNames=cms.vstring("input"),
    outputNames=cms.vstring("pid_output"),
    eid_min_cluster_energy=cms.float(1.0),
    eid_n_layers=cms.int32(50),
    eid_n_clusters=cms.int32(10),
    doPID=cms.int32(1),
    miniBatchSize=cms.untracked.int32(64),
)

_PR_DNN = cms.PSet(
    algo_verbosity=cms.int32(0),
    onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/DNN/patternrecognition/id_v0.onnx"),
    onnxEnergyModelPath=cms.string(""),
    inputNames=cms.vstring("input"),
    output_en=cms.vstring("enreg_output"),
    output_id=cms.vstring("pid_output"),
    eid_min_cluster_energy=cms.float(1),
    eid_n_layers=cms.int32(50),
    eid_n_clusters=cms.int32(10),
    doPID=cms.int32(1),
    doRegression=cms.int32(0),
    type=cms.string("TracksterInferenceByDNN"),
)

_PR_PFN = cms.PSet(
    algo_verbosity=cms.int32(0),
    onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/patternrecognition/id_v0.onnx"),
    onnxEnergyModelPath=cms.string(""),
    inputNames=cms.vstring("input", "input_tr_features"),
    output_en=cms.vstring("enreg_output"),
    output_id=cms.vstring("pid_output"),
    eid_min_cluster_energy=cms.float(1),
    eid_n_layers=cms.int32(50),
    eid_n_clusters=cms.int32(10),
    doPID=cms.int32(1),
    doRegression=cms.int32(0),
    type=cms.string("TracksterInferenceByPFN"),
)

_RECOVERY_PFN = cms.PSet(
    algo_verbosity=cms.int32(0),
    onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/patternrecognition/id_v0.onnx"),
    onnxEnergyModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/patternrecognition/energy_v0.onnx"),
    inputNames=cms.vstring("input", "input_tr_features"),
    output_en=cms.vstring("enreg_output"),
    output_id=cms.vstring("pid_output"),
    eid_min_cluster_energy=cms.float(1),
    eid_n_layers=cms.int32(50),
    eid_n_clusters=cms.int32(10),
    doPID=cms.int32(0),
    doRegression=cms.int32(0),
    type=cms.string("TracksterInferenceByPFN"),
)


# --------------------------------------------------------------------------- #
# Per-iteration presets
# --------------------------------------------------------------------------- #

def apply_iteration_preset(it, name):
    """Populate an :class:`IterationSpec` ``it`` with the standard preset ``name``."""
    fn = _ITERATION_PRESETS.get(name)
    if fn is None:
        from RecoTICL.Configuration.model import PyTICLError
        raise PyTICLError("no iteration preset named %r (known: %s)"
                          % (name, ", ".join(sorted(_ITERATION_PRESETS))))
    fn(it)


def _preset_clue3dhigh(it):
    it.seeding_type = "SeedingRegionGlobal"
    it.filter_type = "ClusterFilterByAlgoAndSize"
    it.filter_params = dict(min_cluster_size=2)
    it.pattern_type = "CLUE3D"
    it.pattern_params = dict(
        criticalDensity=[0.6, 0.6, 0.6],
        criticalEtaPhiDistance=[0.025, 0.025, 0.025],
        kernelDensityFactor=[0.2, 0.2, 0.2],
        algo_verbosity=0,
        doPidCut=True,
        cutHadProb=999,
    )
    it.trackster_extra = dict(
        inferenceAlgo=cms.string("TracksterInferenceByCNN"),
        pluginInferenceAlgoTracksterInferenceByCNN=_CLUE3DHIGH_CNN.clone(),
        pluginInferenceAlgoTracksterInferenceByDNN=_PR_DNN.clone(),
        pluginInferenceAlgoTracksterInferenceByPFN=_PR_PFN.clone(),
    )


def _preset_recovery(it):
    it.seeding_type = "SeedingRegionGlobal"
    it.filter_type = "ClusterFilterByAlgoAndSize"
    it.filter_params = dict(min_cluster_size=2, algo_number=[6, 7, 8])
    it.pattern_type = "Recovery"
    it.pattern_params = dict(algo_verbosity=0)
    it.masks_from = "CLUE3DHigh"
    it.persist = False   # recovery tracksters are intermediate (linked, not kept)
    it.trackster_extra = dict(
        inferenceAlgo=cms.string(""),
        pluginInferenceAlgoTracksterInferenceByPFN=_RECOVERY_PFN.clone(),
    )


def _preset_clue3dbarrel(it):
    it.detector = "Barrel"
    it.seeding_type = "SeedingRegionGlobal"
    it.filter_type = "ClusterFilterByAlgo"
    it.filter_params = dict(algo_number=[10, 11], max_layerId=5)
    it.pattern_type = "CLUE3D"
    it.pattern_params = dict(
        algo_verbosity=0,
        criticalDensity=[0.5, 0.5, 0.5],
        criticalSelfDensity=[0.0, 0.0, 0.0],
        criticalEtaPhiDistance=[3 * 0.0175, 3 * 0.087, 3 * 0.087, 3 * 0.087],
        nearestHigherOnSameLayer=False,
        densityOnSameLayer=False,
        minNumLayerCluster=[1, 1, 1],
        useAbsoluteProjectiveScale=False,
        densitySiblingLayers=[2, 4, 4],
    )


def _preset_cluestering(it):
    # CLUEstering on the layer clusters merged on the device, with the tuned TICLv6 parameters. The PID runs on the
    # host on the converted tracksters, with the CNN and the PID cut of CLUE3DHigh.
    it.pattern_type = "CLUEstering"
    it.pattern_params = dict(
        deltac=1.072,
        rhoc=0.2574,
        outlierDistance=2.490,
        seedingDistance=2.077,
        layerScale=6.341,
        rhocEtaExponent=3.018,
        rhocPivotRadius=0.5486,
        minLayerClusters=2,
        minSiliconCells=2,
    )
    it.trackster_extra = dict(
        doPidCut=cms.bool(True),
        cutHadProb=cms.double(999),
        inferenceAlgo=cms.string("TracksterInferenceByCNN"),
        pluginInferenceAlgoTracksterInferenceByCNN=_CLUE3DHIGH_CNN.clone(),
    )


_ITERATION_PRESETS = {
    "CLUE3DHigh": _preset_clue3dhigh,
    "Recovery": _preset_recovery,
    "CLUE3DBarrel": _preset_clue3dbarrel,
    "CLUEstering": _preset_cluestering,
}


# --------------------------------------------------------------------------- #
# Singleton-stage default overrides (links, superclustering, candidate, pf)
# --------------------------------------------------------------------------- #

def links_defaults():
    """Standard ``ticlTracksterLinks`` overrides (Skeletons linking)."""
    return dict(
        linkingPSet=cms.PSet(
            cylinder_radius_sqr_split=cms.float(9),
            proj_distance_split=cms.float(5),
            track_time_quality_threshold=cms.float(0.5),
            min_num_lcs=cms.uint32(15),
            min_trackster_energy=cms.float(20),
            pca_quality_th=cms.float(0.85),
            dot_prod_th=cms.float(0.97),
            lower_boundary=cms.vfloat(20, 10),
            upper_boundary=cms.vfloat(150, 100),
            upper_distance_projective_sqr=cms.vfloat(4, 60),
            lower_distance_projective_sqr=cms.vfloat(4, 60),
            min_distance_z=cms.vfloat(35, 35),
            upper_distance_projective_sqr_closest_points=cms.vfloat(5, 30),
            lower_distance_projective_sqr_closest_points=cms.vfloat(10, 50),
            max_z_distance_closest_points=cms.vfloat(35, 35),
            cylinder_radius_sqr=cms.vfloat(9, 15),
            deltaRxy=cms.float(4.0),
            algo_verbosity=cms.int32(0),
            type=cms.string("Skeletons"),
        ),
        regressionAndPid=cms.bool(False),
        inferenceAlgo=cms.string(""),
        pluginInferenceAlgoTracksterInferenceByDNN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            inputNames=cms.vstring("input"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            eid_min_cluster_energy=cms.float(1),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            onnxEnergyModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/DNN/linking/energy_v0.onnx"),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/DNN/linking/id_v0.onnx"),
            type=cms.string("TracksterInferenceByDNN"),
        ),
        pluginInferenceAlgoTracksterInferenceByPFN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            inputNames=cms.vstring("input", "input_tr_features"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            eid_min_cluster_energy=cms.float(2.5),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            onnxEnergyModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx"),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/CNN/linking/id_v0.onnx"),
            type=cms.string("TracksterInferenceByPFN"),
        ),
    )


def cornetto_links_defaults():
    """``ticlTracksterLinks`` overrides for v6: :func:`links_defaults` with the Cornetto linking plugin and the tuned
    cone, time, type veto and emission parameters of TICLv6, without the second pass. The EM probability sums photon,
    electron and neutral pion (``emCategories``), the EM definition of the superclustering of the same preset. The
    other parameters keep the plugin defaults."""
    d = links_defaults()
    d["linkingPSet"] = cms.PSet(
        type=cms.string("Cornetto"), algo_verbosity=cms.int32(0),
        emCategories=cms.vint32(0, 1, 3),
        maxLongitudinalDistance=cms.float(80.58),
        maxBackwardDistance=cms.float(18.35),
        emTransverseRadius0=cms.float(1.828),
        emTransverseSlope=cms.float(0.01179),
        transverseRadius0=cms.float(2.683),
        transverseSlope=cms.float(0.01649),
        timeCompatibilityNSigma=cms.float(2.4490096877491254),
        typeVetoProbability=cms.float(0.5576434880810307),
        minEmittedEnergy=cms.float(1.348),
        minEmittedPt=cms.float(0.8179),
        minEmittedEnergyAnyPt=cms.float(0.5779),
        minEmittedEnergyEM=cms.float(0.8516300438820504),
        minEmittedPtEM=cms.float(0.5),
        mergeFragments=cms.bool(False),
        mergeDropped=cms.bool(False),
    )
    return d


def supercluster_dnn_defaults(pid_threshold=None, emission_pid_threshold=None, pid_categories=None):
    """Standard ``ticlTracksterLinksSuperclusteringDNN`` overrides. ``pid_threshold``: min EM probability of a seed.
    ``emission_pid_threshold``: min EM probability of a single-trackster supercluster. ``pid_categories``: the
    ``Trackster::ParticleType`` slots of the EM probability. None keeps the plugin default. The defaults give v5."""
    pset = cms.PSet(
        type=cms.string("SuperClusteringDNN"),
        algo_verbosity=cms.int32(0),
        onnxModelPath=cms.string("RecoHGCal/TICL/data/superclustering/supercls_v3.onnx"),
        nnWorkingPoint=cms.float(0.57247),
    )
    if pid_threshold is not None:
        pset.PIDThreshold = cms.float(pid_threshold)
    if emission_pid_threshold is not None:
        pset.emissionPIDThreshold = cms.float(emission_pid_threshold)
    if pid_categories is not None:
        pset.tracksterPIDCategoriesToFilter = cms.vint32(*pid_categories)
    return dict(linkingPSet=pset)


def candidate_defaults():
    """Standard ``ticlCandidate`` overrides (PFN inference + regression/PID)."""
    return dict(
        inferenceAlgo=cms.string("TracksterInferenceByPFN"),
        regressionAndPid=cms.bool(True),
        pluginInferenceAlgoTracksterInferenceByPFN=cms.PSet(
            algo_verbosity=cms.int32(0),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/CNN/linking/id_v0.onnx"),
            onnxEnergyModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx"),
            inputNames=cms.vstring("input", "input_tr_features"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            eid_min_cluster_energy=cms.float(2.5),
            eid_n_layers=cms.int32(50),
            eid_n_clusters=cms.int32(10),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            type=cms.string("TracksterInferenceByPFN"),
        ),
    )


def pf_defaults():
    """Standard ``pfTICL`` overrides: none, the module defaults."""
    return dict()


# --------------------------------------------------------------------------- #
# Full v5 default configuration
# --------------------------------------------------------------------------- #

def barrel(name="barrel"):
    """Return a :class:`TICLConfig` with the CLUE3DBarrel iteration (ticl_barrel)."""
    cfg = TICLConfig(name).iteration("CLUE3DBarrel").preset()
    cfg.include_mtd = False
    return cfg


def v5(name="v5"):
    """Return a :class:`TICLConfig` reproducing the default ``iterTICLTask`` (v5)."""
    cfg = (TICLConfig(name)
           .iteration("CLUE3DHigh").preset()
           .iteration("Recovery").preset()
           .links(["CLUE3DHigh", "Recovery"], **links_defaults())
           .superclustering_dnn(source="CLUE3DHigh", **supercluster_dnn_defaults())
           .candidate(**candidate_defaults())
           .pf(**pf_defaults()))
    return cfg


def shower_shape_pid(model):
    """The PSet of the shower-shape identification in mixture mode with the model file `model` of
    RecoTICL/Inference/data/showerShapePID."""
    return cms.PSet(type=cms.string("TracksterInferenceByShowerShape"),
                    mode=cms.string("mixture"),
                    onnxModelPath=cms.string("RecoTICL/Inference/data/showerShapePID/" + model),
                    outputNames=cms.vstring("pid"))


def supercluster_dnn_heterogeneous_defaults(pid_threshold=None, emission_pid_threshold=None, pid_categories=None):
    """:func:`supercluster_dnn_defaults` for ``superclustering_dnn_heterogeneous``: the seed PID cut is applied on the
    device, with the pairs; the categories go to both the device and the host modules."""
    producer = {}
    pset = cms.PSet(type=cms.string("SuperClusteringDNNHeterogeneous"),
                    algo_verbosity=cms.int32(0),
                    nnWorkingPoint=cms.float(0.57247))
    if pid_threshold is not None:
        producer["PIDThreshold"] = cms.float(pid_threshold)
    if emission_pid_threshold is not None:
        pset.emissionPIDThreshold = cms.float(emission_pid_threshold)
    if pid_categories is not None:
        producer["tracksterPIDCategoriesToFilter"] = cms.vint32(*pid_categories)
        pset.tracksterPIDCategoriesToFilter = cms.vint32(*pid_categories)
    return dict(producer=producer, linkingPSet=pset)


# Expected raw HGCAL deposit (response + logSlope ln p) p of a charged hadron of momentum p, fitted to the raw energy
# within dR 0.4 of single charged pions without pileup. The interpretation and the arbitration read the same values.
JET_PLUS_TRACK_DEPOSIT = dict(expectedDepositResponse=0.2041, expectedDepositLogSlope=0.0915)


# The jet regions: CLUE in (eta, phi) on the linked tracksters, density radius 0.05, seed density 2 GeV,
# nearest-higher and outlier distance 0.10.
JET_REGIONS = dict(coordinates=cms.string("etaPhi"), criticalDistance=cms.double(0.05),
                   criticalDensity=cms.double(2.0), maxDistance=cms.double(0.10))


def v6(name="v6", target="offline", heterogeneous=False, jet_regions=False):
    """Return a :class:`TICLConfig` for TICLv6, the configuration of the ``ticl_v6`` process modifier: Cornetto
    linking, the interpretation stage (hypotheses, global arbitration, track claim) and the candidates from its maps.
    The interpretation stage runs the PFN energy regression of the v5 candidates and the shower-shape PID. The
    CLUEstering and Cornetto parameters are tuned; the other parameters are the module defaults.
    With ``heterogeneous`` (the ``ticl_v6`` modifier without ``ticl_v6_host``), the shower-shape PID of the
    CLUEstering tracksters, the Recovery iteration, the Cornetto linking and the superclustering DNN run on the device,
    and their results are converted under the same labels. With ``jet_regions``, the offline target also has the jet
    regions of :data:`JET_REGIONS` (``ticlTracksterLinksJetRegions``)."""
    # The PFN gives the energy regression; the PID comes from the shower shape and the layer-cluster profile of the
    # final tracksters and footprints, with the EM score on the scale of the linking CNN of v5 in every energy bin.
    pfn = candidate_defaults()["pluginInferenceAlgoTracksterInferenceByPFN"].clone(
        doPID=cms.int32(0), onnxPIDModelPath=cms.string(""))
    interp = dict(pluginInferenceAlgoTracksterInferenceByPFN=pfn,
                  pidInferenceAlgo=cms.string("TracksterInferenceByShowerShape"),
                  pluginInferenceAlgoTracksterInferenceByShowerShape=shower_shape_pid("mixPID_fin_v2.onnx"))
    # Charged hadrons at high energy. A track with ptError of 0.5 pT or more stays selected when its curvature error is
    # below 0.001 per GeV. No Jet on a footprint with a raw energy below 0.10 of the summed momentum of its tracks. The
    # energy test of a track and its tracksters allows 3 momentum errors. The hypothesis model reads its inputs up to
    # the 99.9% point of its training rows.
    interp.update(
        cutTk=cms.string('1.48 < abs(eta) < 3.0 && pt > 1. && quality("highPurity") && '
                         '(ptError < 0.5 * pt || ptError < 0.001 * pt * pt)'),
        jetInterpretationDescPSet=dict(min_jet_energy_over_p=cms.float(0.10)),
        interpretationDescPSet=dict(energy_margin_n_sigma=cms.float(3.0)),
        arbitrationMaxFeatureRawEnergy=cms.float(236.0),
        arbitrationMaxFeatureTrackP=cms.float(280.0),
        arbitrationMaxFeatureLayerClusters=cms.float(200.0))
    # The energy of a charged hadron adds the claim trackster of its track, and the hadronic trackster calibration is v2.
    cand = dict(useClaimTracksterEnergy=cms.bool(True),
                hadronicTracksterCalibration=cms.string(
                    "RecoTICL/Interpretation/data/chargedEnergy/hadronicTracksterCalibration_v2.onnx"))
    # The first iteration is CLUEstering on the layer clusters merged on the device.
    # Identification from the shower shape and the layer-cluster profile, with the EM score on the scale of the CNN of
    # v5 in every energy bin.
    cfg = TICLConfig(name, target=target).iteration("CLUEstering").preset()
    if heterogeneous:
        cfg.device_pid()
    else:
        cfg.trackster_params(inferenceAlgo=cms.string("TracksterInferenceByShowerShape"),
                             pluginInferenceAlgoTracksterInferenceByShowerShape=shower_shape_pid("mixPID_hi_v2.onnx"))
    cfg = (cfg
           # Recovery makes tracksters only from the layer clusters of at least 50 MeV.
           .iteration("Recovery").preset().masks_from("CLUEstering").pattern_recovery(algo_verbosity=0, minEnergy=0.05)
           .links(["CLUEstering", "Recovery"], on_device=heterogeneous, **cornetto_links_defaults())
           )
    # photon, electron AND neutral_pion: a pi0 is an electromagnetic object.
    sc_cuts = dict(pid_threshold=0.1, emission_pid_threshold=0.3, pid_categories=(0, 1, 3))
    if heterogeneous:
        cfg.superclustering_dnn_heterogeneous(source="CLUEstering", **supercluster_dnn_heterogeneous_defaults(**sc_cuts))
    else:
        cfg.superclustering_dnn(source="CLUEstering", **supercluster_dnn_defaults(**sc_cuts))
    cfg = (cfg
           .interpretations(**interp)
           .candidate(**cand)
           # The candidate producer sets the muon kinematics; pfTICL copies its muon decisions.
           .pf(muonsFromCandidates=cms.bool(True), **pf_defaults()))
    if heterogeneous:
        cfg._by_name["Recovery"].on_device = True
    if cfg.target.name == "offline":
        # A photon or pi0 candidate at or above 10 GeV whose e/gamma supercluster has a type score below 0.35, or
        # that has no supercluster, is a neutral hadron.
        cfg.candidate_spec.update(photonMinScore=cms.float(0.35), photonScoreMinPt=cms.float(10.0),
                                  eGammaScore=cms.InputTag("ticlEGammaSuperClusters", "tracksterScore"),
                                  eGammaTracksters=cms.InputTag("ticlEGammaTracksters"))
        # Jet+Track balance: a trackster with a jet member gives a neutral residual of its raw energy minus the
        # expected raw deposits of its tracks, and its charged candidates keep the track kinematics.
        cfg.interpretations_spec.update({k: cms.float(v) for k, v in JET_PLUS_TRACK_DEPOSIT.items()})
        # A track with a large momentum error in a group with much less raw energy than its expected deposits takes the
        # energy that balances them (correctUnreliableTracks), unless nearby neutral tracksters hold the missing deposit
        # (confirmUnreliableTracksWithNeutrals).
        cfg.candidate_spec.update(jetResidualFromRawDeposit=cms.bool(True), correctUnreliableTracks=cms.bool(True),
                                  confirmUnreliableTracksWithNeutrals=cms.bool(True),
                                  candidateTracksters=dict(**{k: cms.double(v)
                                                              for k, v in JET_PLUS_TRACK_DEPOSIT.items()}))
        # An extra collection, ticlCandidateRegional: the candidates with the regional Jet+Track balance of the final
        # tracksters with at least 20 GeV of jet-member tracks from the first vertex. pfTICL reads ticlCandidate.
        cfg.regional_balance(useCorrectedTrackMomentum=cms.bool(True),
                             **{k: cms.double(v) for k, v in JET_PLUS_TRACK_DEPOSIT.items()})
        if jet_regions:
            cfg.jet_regions(**JET_REGIONS)
    if cfg.target.timing_label is None:
        cfg.include_mtd = False  # a target without MTD timing has no mtdSoA stage
    return cfg
