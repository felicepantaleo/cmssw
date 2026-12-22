def customiseTICLv6HGCalWorkingPoint(process):
    """Offline TICLv6 with the HGCAL-only working point: ticlCLUEstering clusters the silicon layer clusters with 1
    cell, with a short reach and wider CE-E and CE-H silicon scales; ticlCandidate gives the shared layer clusters to
    the tracks by the shower profile and gives whole CLUEstering tracksters to their main track; the track claim of
    ticlTracksterInterpretations uses the local deficit of the jet tracks, the layer clusters of no trackster and the
    whole hadronic leftovers, and protects the energetic neutral leftovers.

    A process without ticlCLUEstering, ticlCandidate and ticlTracksterInterpretations is returned unchanged."""
    needed = ("ticlCLUEstering", "ticlCandidate", "ticlTracksterInterpretations")
    missing = [name for name in needed if not hasattr(process, name)]
    if len(missing) == len(needed):
        return process
    if missing:
        raise RuntimeError("customiseTICLv6HGCalWorkingPoint: the process has no " + ", ".join(missing))
    if not hasattr(process.ticlCandidate, "candidateTracksters"):
        raise RuntimeError("customiseTICLv6HGCalWorkingPoint: ticlCandidate (%s) has no parameter candidateTracksters"
                           % process.ticlCandidate.type_())
    clustering = process.ticlCLUEstering
    clustering.minSiliconCells = 1
    clustering.sigmaT = [0.0028375, 0.00375, 0.01649]
    clustering.singleCellReach = 0.35

    candidateTracksters = process.ticlCandidate.candidateTracksters
    candidateTracksters.budgetScale = 2.0
    candidateTracksters.radius0 = 5.0
    candidateTracksters.profileLength = 0.7
    candidateTracksters.wholeFraction = 0.7

    interpretations = process.ticlTracksterInterpretations
    interpretations.arbitrationTrackClaimJetLocalDeficit = True
    interpretations.arbitrationTrackClaimJetLocalDeficitCapped = True
    interpretations.arbitrationTrackClaimProtectNeutralEnergy = 5.0
    interpretations.arbitrationTrackClaimUnclusteredMinEnergy = 0.05
    interpretations.arbitrationTrackClaimWholeDepositScale = 1.5
    interpretations.arbitrationTrackClaimWholeMaxEnergy = 10.0
    interpretations.arbitrationTrackClaimWholeRadius0 = 8.0
    return process
