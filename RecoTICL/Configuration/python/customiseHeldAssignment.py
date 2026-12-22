import copy

import FWCore.ParameterSet.Config as cms


def customiseHeldAssignment(process, minConfidence=0.5):
    """Switches on the moves of held layer clusters between the candidates of ticlCandidate.

    A copy of ticlCandidate without moves gives the candidates; ticlHeldAssignment runs the network on them and gives
    the moves; ticlCandidate applies the moves. A held layer cluster moves when the probability of its best candidate
    is at least minConfidence (0: no threshold).

    Call this function after every other change of ticlCandidate: the copy must have the configuration of
    ticlCandidate. ticlCandidate throws when the moves were made for other candidates than its own. A second call
    changes only minConfidence. A process without ticlCandidate is returned unchanged."""
    if not hasattr(process, "ticlCandidate"):
        return process
    candidate = process.ticlCandidate
    missing = [name for name in ("layerClusters", "candidateTracksters", "tracks", "interpretations", "propagator")
               if not hasattr(candidate, name)]
    if missing:
        raise RuntimeError("customiseHeldAssignment: ticlCandidate (%s) has no parameter %s"
                           % (candidate.type_(), ", ".join(missing)))
    if not hasattr(process, "ticlCandidateTask"):
        raise RuntimeError("customiseHeldAssignment: the process has ticlCandidate and no ticlCandidateTask")
    if hasattr(process, "ticlHeldAssignment"):
        process.ticlHeldAssignment.minConfidence = minConfidence
        return process
    process.ticlCandidateBeforeMoves = candidate.clone(heldAssignment=cms.InputTag(""))
    process.ticlHeldAssignment = cms.EDProducer(
        "HeldAssignmentProducer@alpaka",
        layerClusters=copy.deepcopy(candidate.layerClusters),
        layerClusterTimes=copy.deepcopy(candidate.candidateTracksters.layerClustersTime),
        candidates=cms.InputTag("ticlCandidateBeforeMoves"),
        tracks=copy.deepcopy(candidate.tracks),
        tracksters=copy.deepcopy(candidate.interpretations),
        propagator=copy.deepcopy(candidate.propagator),
        minConfidence=cms.double(minConfidence),
    )
    candidate.heldAssignment = cms.InputTag("ticlHeldAssignment")
    process.ticlCandidateTask.add(process.ticlCandidateBeforeMoves, process.ticlHeldAssignment)
    # one thread for PyTorch on the host
    if not hasattr(process, "PyTorchService"):
        process.PyTorchService = cms.Service("PyTorchService")
    return process


def customiseHeldAssignmentNoMinConfidence(process):
    return customiseHeldAssignment(process, 0.0)
