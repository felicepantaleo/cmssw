def customiseTICLv6JetRegions(process):
    """Offline TICLv6 with the jet regions of presets.v6(jet_regions=True): the module ticlTracksterLinksJetRegions in
    the linking Task, the regional balance of ticlCandidateRegional on the jet regions, and the Jet hypotheses of the
    jet regions in ticlTracksterInterpretations."""
    from RecoTICL.Configuration.presets import v6
    modules = v6(jet_regions=True).assemble().modules
    process.ticlTracksterLinksJetRegions = modules["ticlTracksterLinksJetRegions"]
    process.ticlTracksterLinksTask.add(process.ticlTracksterLinksJetRegions)
    for name in ("regions", "regionMembers", "regionCoordinates", "regionMaxDistance"):
        setattr(process.ticlCandidateRegional, name, getattr(modules["ticlCandidateRegional"], name))
    process.ticlTracksterInterpretations.jetRegionTracksters = modules["ticlTracksterInterpretations"].jetRegionTracksters
    return process
