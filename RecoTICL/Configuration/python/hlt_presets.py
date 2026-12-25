# Original Author: Felice Pantaleo, CERN, felice.pantaleo@cern.ch
"""Phase-2 HLT presets for the TICL chain (HLTIterTICLSequence).

The HLT iterations (CLUE3DHigh, Recovery) share the offline algorithm presets;
only the labels and inputs differ (handled by the HLT :class:`Target`).  The
singletons (links / candidate / pf) are HLT-tuned and defined here.  pyTICL
reproduces ``HLTIterTICLSequence`` byte-for-byte (see test_reproduce_hlt.py).
"""

import FWCore.ParameterSet.Config as cms

from RecoTICL.Configuration.model import TICLConfig


def hlt_links_defaults():
    """Overrides for hltTiclTracksterLinks (HLT Skeletons linking, empty ONNX)."""
    return dict(
        regressionAndPid=cms.bool(False),
        inferenceAlgo=cms.string(""),
        linkingPSet=cms.PSet(
            algo_verbosity=cms.int32(0),
            cylinder_radius_sqr=cms.vfloat(9, 15),
            cylinder_radius_sqr_split=cms.float(9),
            deltaRxy=cms.float(4),
            dot_prod_th=cms.float(0.97),
            lower_boundary=cms.vfloat(20, 10),
            lower_distance_projective_sqr=cms.vfloat(4, 60),
            lower_distance_projective_sqr_closest_points=cms.vfloat(10, 50),
            max_z_distance_closest_points=cms.vfloat(35, 35),
            min_distance_z=cms.vfloat(35, 35),
            min_num_lcs=cms.uint32(15),
            min_trackster_energy=cms.float(20),
            onnxModelPath=cms.string(""),
            pca_quality_th=cms.float(0.85),
            proj_distance_split=cms.float(5),
            track_time_quality_threshold=cms.float(0.5),
            type=cms.string("Skeletons"),
            upper_boundary=cms.vfloat(150, 100),
            upper_distance_projective_sqr=cms.vfloat(4, 60),
            upper_distance_projective_sqr_closest_points=cms.vfloat(5, 30),
        ),
        pluginInferenceAlgoTracksterInferenceByDNN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            eid_min_cluster_energy=cms.float(1),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            inputNames=cms.vstring("input"),
            onnxEnergyModelPath=cms.string(""),
            onnxPIDModelPath=cms.string(""),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            type=cms.string("TracksterInferenceByDNN"),
        ),
        pluginInferenceAlgoTracksterInferenceByPFN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            eid_min_cluster_energy=cms.float(1),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            inputNames=cms.vstring("input", "input_tr_features"),
            miniBatchSize=cms.untracked.int32(64),
            onnxEnergyModelPath=cms.string(""),
            onnxPIDModelPath=cms.string(""),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            type=cms.string("TracksterInferenceByPFN"),
        ),
    )


def hlt_clue3dhigh_inference():
    """HLT CLUE3DHigh pattern-recognition DNN/PFN PSets (differ from offline:
    no eid_min_cluster_energy in DNN, miniBatchSize added in PFN)."""
    return dict(
        pluginInferenceAlgoTracksterInferenceByDNN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(0),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            inputNames=cms.vstring("input"),
            onnxEnergyModelPath=cms.string(""),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/DNN/patternrecognition/id_v0.onnx"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            type=cms.string("TracksterInferenceByDNN"),
        ),
        pluginInferenceAlgoTracksterInferenceByPFN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(0),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            inputNames=cms.vstring("input", "input_tr_features"),
            miniBatchSize=cms.untracked.int32(64),
            onnxEnergyModelPath=cms.string(""),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/patternrecognition/id_v0.onnx"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            type=cms.string("TracksterInferenceByPFN"),
        ),
    )


def hlt_candidate_defaults():
    """Overrides for hltTiclCandidate (PFN inference). The HLT target sets the track, muon and timing inputs."""
    return dict(
        inferenceAlgo=cms.string("TracksterInferenceByPFN"),
        regressionAndPid=cms.bool(True),
        pluginInferenceAlgoTracksterInferenceByPFN=cms.PSet(
            algo_verbosity=cms.int32(0),
            doPID=cms.int32(1),
            doRegression=cms.int32(1),
            eid_min_cluster_energy=cms.float(2.5),
            eid_n_clusters=cms.int32(10),
            eid_n_layers=cms.int32(50),
            inputNames=cms.vstring("input", "input_tr_features"),
            onnxEnergyModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx"),
            onnxPIDModelPath=cms.string("RecoHGCal/TICL/data/ticlv5/onnx_models/CNN/linking/id_v0.onnx"),
            output_en=cms.vstring("enreg_output"),
            output_id=cms.vstring("pid_output"),
            type=cms.string("TracksterInferenceByPFN"),
        ),
    )


def v5_hlt(name="v5_hlt"):
    """Return a :class:`TICLConfig` reproducing HLTIterTICLSequence (9 modules)."""
    cfg = (TICLConfig(name, target="HLT")
           .iteration("CLUE3DHigh").preset().trackster_params(**hlt_clue3dhigh_inference())
           .iteration("Recovery").preset().masks_from("CLUE3DHigh")
           .links(["CLUE3DHigh", "Recovery"], **hlt_links_defaults())
           .candidate(**hlt_candidate_defaults())
           .pf())
    cfg.include_mtd = False   # the HLT iterTICL sequence has no mtdSoA stage
    return cfg


def v6_hlt(name="v6_hlt"):
    """Return the :class:`TICLConfig` of TICLv6 on the HLT target, with the device chain."""
    from RecoTICL.Configuration.presets import v6
    return v6(name, target="HLT", heterogeneous=True)


# The TICLv5 modules and sequences of the HLT menu that TICLv6 does not use.
_V5_ONLY_MODULES = ("hltFilteredLayerClustersCLUE3DHigh", "hltTiclSeedingGlobal", "hltTiclTrackstersCLUE3DHigh",
                    "hltFilteredLayerClustersRecovery", "hltTiclLayerTileProducer")
_V5_ONLY_SEQUENCES = ("HLTTiclTrackstersCLUE3DHighStepSequence", "HLTTiclTrackstersRecoverySequence")


def _replace_input_label(pset, old, new, instances=True, skip=()):
    """Replaces module ``old`` by ``new`` in the InputTags of ``pset``. Without ``instances``, a tag of ``old`` with a
    product instance is kept. The parameters ``skip`` are kept."""
    for name in pset.parameterNames_():
        if name in skip:
            continue
        value = getattr(pset, name)
        if isinstance(value, cms.InputTag):
            if value.getModuleLabel() == old and (instances or not value.getProductInstanceLabel()):
                value.setModuleLabel(new)
        elif isinstance(value, cms.VInputTag):
            for i, item in enumerate(value):
                tag = item if isinstance(item, cms.InputTag) else cms.InputTag(item)
                if tag.getModuleLabel() == old and (instances or not tag.getProductInstanceLabel()):
                    tag.setModuleLabel(new)
                    value[i] = tag if isinstance(item, cms.InputTag) else tag.value()
        elif isinstance(value, cms.PSet):
            _replace_input_label(value, old, new, instances, skip)
        elif isinstance(value, cms.VPSet):
            for item in value:
                _replace_input_label(item, old, new, instances, skip)


def _containers(process):
    return list(process.sequences_().values()) + list(process.paths_().values()) + list(process.endpaths_().values())


def _use_v6_egamma(process, target):
    """The unseeded HGCAL e/gamma superclusters are the TICLv6 e/gamma tracksters of the interpretation stage."""
    from RecoTICL.ParticleFlow.ticlEGammaTrackstersProducer_cfi import ticlEGammaTrackstersProducer
    from RecoTICL.ParticleFlow.ticlEGammaSuperClustersProducer_cfi import ticlEGammaSuperClustersProducer
    from HLTrigger.Configuration.HLT_75e33.modules.hltHGCalRecHitMap_cfi import hltHGCalRecHitMap
    old_label = "hltTiclEGammaSuperClusterProducerUnseeded"
    if not hasattr(process, old_label):
        return
    interpretations = getattr(process, target.interpretations_label)
    egamma_input = getattr(process, interpretations.egamma_tracksters_collections[0].getModuleLabel())
    if not hasattr(process, "hltHGCalRecHitMap"):
        process.hltHGCalRecHitMap = hltHGCalRecHitMap
    process.hltTiclEGammaTracksters = ticlEGammaTrackstersProducer.clone(interpretations=target.interpretations_label)
    # No HLT module reads the type score.
    process.hltTiclEGammaSuperClustersUnseeded = ticlEGammaSuperClustersProducer.clone(
        eGammaTracksters="hltTiclEGammaTracksters",
        inputTracksters=egamma_input.tracksters_collections[0],
        layerClusters=interpretations.layer_clusters,
        hitMap="hltHGCalRecHitMap:hgcalRecHitMap",
        hits="hltHGCalRecHitMap:RefProdVectorHGCRecHitCollection",
        tracks=interpretations.tracks,
        interpretations=target.interpretations_label,
        typeScoreModel="")
    # The interpretation stage reads the tracks, the muons and the final tracksters. The muons read the muon digis.
    process.HLTTiclEGammaSuperClustersUnseededSequence = cms.Sequence(
        process.HLTRawToDigiSequence + process.HLTTrackingSequence + process.HLTMuonsSequence +
        process.HLTTiclIterationsSequence +
        process.HLTTiclTracksterLinksSequence + interpretations + process.hltTiclEGammaTracksters +
        process.hltHGCalRecHitMap + process.hltTiclEGammaSuperClustersUnseeded)
    old = getattr(process, old_label)
    for container in _containers(process):
        container.replace(old, process.HLTTiclEGammaSuperClustersUnseededSequence)
    for modules in (process.producers_(), process.filters_(), process.analyzers_()):
        for module in modules.values():
            _replace_input_label(module, old_label, "hltTiclEGammaSuperClustersUnseeded")
    delattr(process, old_label)


def use_v6(process):
    """Make the Phase-2 HLT menu in ``process`` run TICLv6 (:func:`v6_hlt`) in the place of TICLv5 (:func:`v5_hlt`).
    The unseeded e/gamma superclusters are the TICLv6 e/gamma tracksters (:func:`_use_v6_egamma`). The L1-seeded
    e/gamma chain keeps the TICLv5 superclusters."""
    assembled = v6_hlt().assemble()
    target = assembled.target
    old_sequences = dict(process.sequences_())
    old_first = process.hltTiclTrackstersCLUE3DHigh
    for label, module in assembled.modules.items():
        setattr(process, label, module)
    for name, sequence in assembled.tasks.items():
        setattr(process, name, sequence)
    # A sequence of the menu that runs the first iteration or the superclustering alone runs the TICLv6 sequence.
    superclustering = getattr(process, target.supercluster_dnn_label)
    containers = [s for n, s in old_sequences.items() if n not in assembled.tasks and n not in _V5_ONLY_SEQUENCES]
    containers += list(process.paths_().values())
    for container in containers:
        container.replace(old_first, process.HLTTiclTrackstersCLUEsteringStepSequence)
        container.replace(superclustering, process.HLTTiclSuperclusteringSequence)
    for name in _V5_ONLY_SEQUENCES + _V5_ONLY_MODULES:
        if hasattr(process, name):
            delattr(process, name)
    # A reader of the first iteration reads CLUEstering. A reader of the final tracksters, other than the module of
    # the PF candidates, reads the interpretation stage.
    for modules in (process.producers_(), process.filters_(), process.analyzers_()):
        for label, module in modules.items():
            _replace_input_label(module, "hltTiclTrackstersCLUE3DHigh", target.trackster_label("CLUEstering"))
            if label != target.pf_label:
                _replace_input_label(module, target.candidate_label, target.interpretations_label)
    _use_v6_claim_from_device(process, target)
    _use_v6_egamma(process, target)
    _use_v6_device_regression(process, target)
    return process


# The modules that read the final tracksters from their "tracksters" parameter, when it is set.
_FINAL_TRACKSTER_READERS = ("TICLCandidateArbitrationProducer", "TICLEGammaTrackstersProducer")


def _use_v6_device_regression(process, target):
    """The energy regression of the final tracksters runs in TracksterPFNRegressionProducer, on the device of the menu:
    the interpretation stage has no energy model, and every reader of the final tracksters reads the tracksters of the
    regression module."""
    label = target.interpretations_label
    interpretations = getattr(process, label)
    if interpretations.inferenceAlgo.value() != "TracksterInferenceByPFN" or not interpretations.pidInferenceAlgo.value():
        return
    from RecoTICL.Inference.tracksterPFNRegressionProducer_cfi import tracksterPFNRegressionProducer
    pfn = interpretations.pluginInferenceAlgoTracksterInferenceByPFN
    regression_label = label + "Regression"
    regression = tracksterPFNRegressionProducer.clone(
        tracksters=label,
        layerClusters=interpretations.layer_clusters,
        energyThreshold=float(pfn.eid_min_cluster_energy.value()))
    if pfn.onnxEnergyModelPath.value() != regression.onnxModel.value():
        raise RuntimeError("%s has the energy model %s: give TracksterPFNRegressionProducer this model in both formats"
                           % (label, pfn.onnxEnergyModelPath.value()))
    pfn.doPID = 0
    pfn.doRegression = 0
    pfn.onnxPIDModelPath = ""
    pfn.onnxEnergyModelPath = ""
    setattr(process, regression_label, regression)
    for container in _containers(process):
        try:
            index = container.index(interpretations)
        except ValueError:
            continue
        container.insert(index + 1, regression)
    # A parameter "interpretations" names the maps of the interpretation stage.
    for modules in (process.producers_(), process.filters_(), process.analyzers_()):
        for module in modules.values():
            if module is regression:
                continue
            if module.type_() in _FINAL_TRACKSTER_READERS and module.interpretations.getModuleLabel() == label:
                module.tracksters = cms.InputTag(regression_label)
            _replace_input_label(module, label, regression_label, instances=False, skip=("interpretations",))


def _use_v6_claim_from_device(process, target):
    """The track claim reads the recovery layer clusters from the device tracksters, and the menu runs no host
    recovery tracksters: the claim is their only reader. The pool order stays the same, because the recovery
    tracksters are the last claim input."""
    interpretations = getattr(process, target.interpretations_label)
    host = target.trackster_label("Recovery")
    claim = [tag.getModuleLabel() if isinstance(tag, cms.InputTag) else str(tag).split(":")[0]
             for tag in interpretations.claimUnlinkedTracksters]
    if not claim or claim[-1] != host or not hasattr(process, host):
        return
    interpretations.claimUnlinkedTracksters = cms.VInputTag(*claim[:-1])
    interpretations.claimUnlinkedTrackstersSoA = cms.VInputTag(getattr(process, host).src)
    delattr(process, host)
