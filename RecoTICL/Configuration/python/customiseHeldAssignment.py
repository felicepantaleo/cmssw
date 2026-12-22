import FWCore.ParameterSet.Config as cms


def customiseHeldAssignment(process, minConfidence=0.5):
    """Switches on the moves of held layer clusters between the candidates of ticlCandidate.

    A copy of ticlCandidate without moves gives the candidates; ticlHeldAssignment runs the network on them and gives
    the moves; ticlCandidate applies the moves. A held layer cluster moves when the probability of its best candidate
    is at least minConfidence (0: no threshold)."""
    process.ticlCandidateBeforeMoves = process.ticlCandidate.clone()
    process.ticlHeldAssignment = cms.EDProducer(
        "HeldAssignmentProducer@alpaka",
        layerClusters=process.ticlCandidate.layerClusters,
        layerClusterTimes=process.ticlCandidate.candidateTracksters.layerClustersTime,
        candidates=cms.InputTag("ticlCandidateBeforeMoves"),
        tracks=process.ticlCandidate.tracks,
        tracksters=process.ticlCandidate.interpretations,
        propagator=process.ticlCandidate.propagator,
        minConfidence=cms.double(minConfidence),
    )
    process.ticlCandidate.heldAssignment = cms.InputTag("ticlHeldAssignment")
    process.ticlCandidateTask.add(process.ticlCandidateBeforeMoves, process.ticlHeldAssignment)
    # one thread for PyTorch on the host
    if not hasattr(process, "PyTorchService"):
        process.PyTorchService = cms.Service("PyTorchService")
    return process


def customiseHeldAssignmentNoMinConfidence(process):
    return customiseHeldAssignment(process, 0.0)
