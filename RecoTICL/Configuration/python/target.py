# Original Author: Felice Pantaleo, CERN, felice.pantaleo@cern.ch
"""Reconstruction targets: offline vs Phase-2 HLT.

The same builder declaration can be emitted for different targets.  A ``Target``
captures everything that differs between them: the module label scheme, the
merged layer-cluster source (and the other shared inputs derived from it), the
shared module labels (seeding / tile / links / candidate / pf), and whether the
stages are grouped into ``cms.Task`` (offline) or ``cms.Sequence`` (HLT).
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import FWCore.ParameterSet.Config as cms


@dataclass(frozen=True)
class Target:
    name: str
    trackster_prefix: str
    filter_prefix: str
    seeding_labels: Dict[str, str]
    layer_tile_label: str
    links_label: str
    supercluster_dnn_label: str
    interpretations_label: str
    candidate_label: str
    mtd_label: str
    pf_label: str
    grouping: str                       # 'Task' or 'Sequence'
    # names of the assembled groups (Tasks/Sequences); 'step' is a template
    group_names: Dict[str, str] = field(default_factory=dict)
    # merged layer-cluster module; None -> keep the cfi defaults (offline)
    merged_lc: Optional[str] = None
    # the same layer clusters merged on the device, read by a CLUEstering iteration; None -> keep the cfi default
    # (offline). A target that remaps merged_lc must also name this one.
    merged_lc_soa: Optional[str] = None
    # the cfi that defines that merge, when the CLUEstering step schedules it (HLT); None -> the merge is in the
    # local reconstruction (offline)
    merged_lc_soa_cfi: Optional[str] = None
    # labels of the device modules of a CLUEstering iteration: CLUEstering, then the tracksters built on the device
    cluestering_label: str = "ticlCLUEstering"
    soa_tracksters_label: str = "ticlSoATracksters"
    # label of those tracksters with their PID on the device
    soa_pid_tracksters_label: str = "ticlSoATrackstersPID"
    # label of the device module of the heterogeneous superclustering DNN: the pairs and their scores
    supercluster_producer_label: str = "ticlSuperclusteringDNN"
    # prefix of the layer cluster masks on the device, named after the iteration whose tracksters they mask
    mask_soa_prefix: str = "ticlLayerClusterMask"
    # InputTag for layer_clusters_barrel_tiles; None -> keep the cfi default
    barrel_tile_tag: Optional[object] = None
    # label of the barrel TICLLayerTile producer (created for barrel iterations)
    barrel_tile_label: str = "ticlLayerTileBarrel"
    # inputs from outside TICL: tracks, muons, GSF tracks (None: not used) and MTD timing (None: not used)
    tracks_label: str = "generalTracks"
    muons_label: str = "muons1stStep"
    gsf_tracks_label: Optional[str] = "electronGsfTracks"
    timing_label: Optional[str] = "mtdSoA"
    # label of the candidates with the regional Jet+Track balance, and the vertices of its gate (None: not used)
    regional_label: str = "ticlCandidateRegional"
    # label of the jet regions: a second linking of the linked tracksters with the CLUEstering2D plugin
    jet_regions_label: str = "ticlTracksterLinksJetRegions"
    vertices_label: Optional[str] = "offlinePrimaryVertices4D"

    # -- group naming ------------------------------------------------------ #

    def gname(self, role, name=None):
        tmpl = self.group_names[role]
        return tmpl.format(name=name) if name is not None else tmpl

    # -- label helpers ----------------------------------------------------- #

    def trackster_label(self, name):
        return self.trackster_prefix + name

    def filter_label(self, name):
        return self.filter_prefix + name

    def seeding_label(self, seeding_type):
        return self.seeding_labels.get(seeding_type)

    # -- labels of the device modules ------------------------------------- #

    def soa_trackster_label(self, name):
        """The tracksters of iteration ``name`` built on the device, for an iteration other than CLUEstering."""
        return self.trackster_prefix + name + "SoA"

    def refs_label(self, name):
        """The ordered list that holds the device tracksters of iteration ``name`` alone."""
        return self.trackster_prefix + name + "Refs"

    def mask_soa_label(self, name):
        """The layer cluster mask on the device after iteration ``name``."""
        return self.mask_soa_prefix + name + "SoA"

    def filter_soa_label(self, name):
        return self.filter_prefix + name + "SoA"

    def pid_soa_label(self, name):
        """The PID probabilities of the host tracksters of iteration ``name`` as a SoA for the device."""
        return self.trackster_prefix + name + "PidSoA"

    @property
    def links_soa_label(self):
        return self.links_label + "SoA"

    @property
    def links_refs_label(self):
        """The ordered list of the device trackster collections that the device linking reads."""
        return self.links_label + "InputRefs"

    # -- shared input tags derived from the merged layer clusters ---------- #

    def lc_tag(self):
        return cms.InputTag(self.merged_lc) if self.merged_lc else None

    def lc_time_tag(self):
        return cms.InputTag(self.merged_lc, "timeLayerCluster") if self.merged_lc else None

    def initial_mask_tag(self):
        return cms.InputTag(self.merged_lc, "InitialLayerClustersMask") if self.merged_lc else None

    def initial_mask_str(self):
        # the "module:instance" string form, as the baseline renders VInputTags
        return "%s:InitialLayerClustersMask" % self.merged_lc if self.merged_lc else None


OFFLINE = Target(
    name="offline",
    trackster_prefix="ticlTracksters",
    filter_prefix="filteredLayerClusters",
    seeding_labels={"SeedingRegionGlobal": "ticlSeedingGlobal",
                    "SeedingRegionByTracks": "ticlSeedingTrk"},
    layer_tile_label="ticlLayerTileProducer",
    links_label="ticlTracksterLinks",
    supercluster_dnn_label="ticlTracksterLinksSuperclusteringDNN",
    interpretations_label="ticlTracksterInterpretations",
    candidate_label="ticlCandidate",
    mtd_label="mtdSoA",
    pf_label="pfTICL",
    grouping="Task",
    group_names={
        "layer_tile": "ticlLayerTileTask",
        "step": "ticl{name}StepTask",
        "iterations": "ticlIterationsTask",
        "superclustering": "ticlEndcapSuperclusteringTask",
        "links": "ticlTracksterLinksTask",
        "merge": "mergeTICLTask",
        "mtd": "mtdSoATask",
        "candidate": "ticlCandidateTask",
        "pf": "ticlPFTask",
        "top": "iterTICLTask",
    },
    merged_lc=None,
    barrel_tile_tag=None,
)


HLT = Target(
    name="HLT",
    trackster_prefix="hltTiclTracksters",
    filter_prefix="hltFilteredLayerClusters",
    seeding_labels={"SeedingRegionGlobal": "hltTiclSeedingGlobal",
                    "SeedingRegionByL1": "hltTiclSeedingL1"},
    layer_tile_label="hltTiclLayerTileProducer",
    links_label="hltTiclTracksterLinks",
    supercluster_dnn_label="hltTiclTracksterLinksSuperclusteringDNNUnseeded",
    interpretations_label="hltTiclTracksterInterpretations",
    candidate_label="hltTiclCandidate",
    mtd_label="hltMtdSoA",
    pf_label="hltPfTICL",
    regional_label="hltTiclCandidateRegional",
    jet_regions_label="hltTiclTracksterLinksJetRegions",
    vertices_label=None,
    grouping="Sequence",
    group_names={
        "layer_tile": "HLTTiclLayerTileSequence",
        "step": "HLTTiclTracksters{name}StepSequence",
        "iterations": "HLTTiclIterationsSequence",
        "superclustering": "HLTTiclSuperclusteringSequence",
        "links": "HLTTiclTracksterLinksSequence",
        "merge": "HLTMergeTICLSequence",
        "mtd": "HLTMtdSoASequence",
        "candidate": "HLTTiclCandidateSequence",
        "pf": "HLTTiclPFSequence",
        "top": "HLTIterTICLSequence",
    },
    merged_lc="hltMergeLayerClusters",
    merged_lc_soa="hltHgcalSoAMergeLayerClusters",
    merged_lc_soa_cfi="RecoTICL.LayerClustering.hltHgcalSoAMergeLayerClusters_cfi",
    cluestering_label="hltTiclCLUEstering",
    soa_tracksters_label="hltTiclSoATracksters",
    soa_pid_tracksters_label="hltTiclSoATrackstersPID",
    supercluster_producer_label="hltTiclSuperclusteringDNN",
    mask_soa_prefix="hltTiclLayerClusterMask",
    barrel_tile_tag=cms.InputTag("hltTiclLayerTileBarrelProducer", "ticlLayerTilesBarrel"),
    barrel_tile_label="hltTiclLayerTileBarrelProducer",
    tracks_label="hltGeneralTracks",
    muons_label="hltPhase2L3Muons",
    gsf_tracks_label=None,
    timing_label=None,
)


TARGETS = {"offline": OFFLINE, "HLT": HLT}
