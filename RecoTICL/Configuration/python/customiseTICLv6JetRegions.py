def customiseTICLv6JetRegions(process):
    """Offline TICLv6 with the jet regions of presets.v6(jet_regions=True): the module ticlTracksterLinksJetRegions in
    the linking Task."""
    from RecoTICL.Configuration.presets import v6
    modules = v6(jet_regions=True).assemble().modules
    process.ticlTracksterLinksJetRegions = modules["ticlTracksterLinksJetRegions"]
    process.ticlTracksterLinksTask.add(process.ticlTracksterLinksJetRegions)
    return process
