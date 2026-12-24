import copy

import FWCore.ParameterSet.Config as cms

# The candidate producer, its copy without moves, the network and the schedule that holds them: offline and HLT.
_LABELS = (("ticlCandidate", "ticlCandidateBeforeMoves", "ticlHeldAssignment", "ticlCandidateTask"),
           ("hltTiclCandidate", "hltTiclCandidateBeforeMoves", "hltTiclHeldAssignment", "HLTTiclCandidateSequence"))


def customiseHeldAssignment(process, minConfidence=0.5):
    """Switches on the moves of held layer clusters between the candidates of ticlCandidate and of hltTiclCandidate.

    A copy of the candidate producer without moves gives the candidates; the network (ticlHeldAssignment,
    hltTiclHeldAssignment) runs on them and on the tracksters that the candidate producer reads, and gives the moves;
    the candidate producer applies the moves. A held layer cluster moves when the probability of its best candidate
    is at least minConfidence (0: no threshold).

    Call this function after every other change of the candidate producer: the copy must have its configuration.
    The candidate producer throws when the moves were made for other candidates than its own. A second call changes
    only minConfidence. A process without ticlCandidate and without hltTiclCandidate is returned unchanged."""
    for labels in _LABELS:
        if hasattr(process, labels[0]):
            _customise(process, minConfidence, *labels)
    return process


def _customise(process, minConfidence, label, beforeLabel, heldLabel, scheduleLabel):
    candidate = getattr(process, label)
    missing = [name for name in ("layerClusters", "candidateTracksters", "tracks", "interpretations", "propagator")
               if not hasattr(candidate, name)]
    if missing:
        raise RuntimeError("customiseHeldAssignment: %s (%s) has no parameter %s"
                           % (label, candidate.type_(), ", ".join(missing)))
    if not hasattr(process, scheduleLabel):
        raise RuntimeError("customiseHeldAssignment: the process has %s and no %s" % (label, scheduleLabel))
    if hasattr(process, heldLabel):
        getattr(process, heldLabel).minConfidence = minConfidence
        return
    # The candidate producer reads its tracksters tag when it is set, else its interpretations.
    tracksters = candidate.interpretations
    if hasattr(candidate, "tracksters") and candidate.tracksters.getModuleLabel():
        tracksters = candidate.tracksters
    before = candidate.clone(heldAssignment=cms.InputTag(""))
    held = cms.EDProducer(
        "HeldAssignmentProducer@alpaka",
        layerClusters=copy.deepcopy(candidate.layerClusters),
        layerClusterTimes=copy.deepcopy(candidate.candidateTracksters.layerClustersTime),
        candidates=cms.InputTag(beforeLabel),
        tracks=copy.deepcopy(candidate.tracks),
        tracksters=copy.deepcopy(tracksters),
        propagator=copy.deepcopy(candidate.propagator),
        minConfidence=cms.double(minConfidence),
    )
    setattr(process, beforeLabel, before)
    setattr(process, heldLabel, held)
    candidate.heldAssignment = cms.InputTag(heldLabel)
    schedule = getattr(process, scheduleLabel)
    if isinstance(schedule, cms.Task):
        schedule.add(before, held)
    else:
        # In a sequence, the copy and the network run before the candidate producer.
        index = schedule.index(candidate)
        schedule.insert(index, held)
        schedule.insert(index, before)
    # one thread for PyTorch on the host
    if not hasattr(process, "PyTorchService"):
        process.PyTorchService = cms.Service("PyTorchService")


def customiseHeldAssignmentNoMinConfidence(process):
    return customiseHeldAssignment(process, 0.0)
