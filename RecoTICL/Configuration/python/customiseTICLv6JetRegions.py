def customiseTICLv6JetRegions(process):
    """Offline TICLv6 with the jet regions of presets.v6(jet_regions=True): the module ticlTracksterLinksJetRegions in
    the linking Task, and the regional balance of ticlCandidateRegional on the jet regions."""
    from RecoTICL.Configuration.presets import v6
    modules = v6(jet_regions=True).assemble().modules
    process.ticlTracksterLinksJetRegions = modules["ticlTracksterLinksJetRegions"]
    process.ticlTracksterLinksTask.add(process.ticlTracksterLinksJetRegions)
    for name in ("regions", "regionMembers", "regionCoordinates", "regionMaxDistance"):
        setattr(process.ticlCandidateRegional, name, getattr(modules["ticlCandidateRegional"], name))
    return process
