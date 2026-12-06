#!/usr/bin/env python3
"""The jet regions of TICLv6: absent by default, and with jet_regions the first input of ticlTracksterLinksJetRegions
is the input of the interpretation stage, so that its member indices below the size of that collection are footprint
tracksters."""

import sys

import FWCore.ParameterSet.Config as cms

from RecoTICL.Configuration import presets

LABEL = "ticlTracksterLinksJetRegions"


def tags(vtag):
    return [t.value() if isinstance(t, cms.InputTag) else str(t) for t in vtag]


def main():
    ok = True
    off = presets.v6().assemble().modules
    if LABEL in off:
        print("FAIL: %s is in the default v6 preset" % LABEL)
        ok = False
    for target in ("HLT",):
        if any("JetRegions" in label for label in presets.v6(target=target, jet_regions=True).assemble().modules):
            print("FAIL: the %s target has jet regions" % target)
            ok = False
    on = presets.v6(jet_regions=True).assemble().modules
    regions = on.get(LABEL)
    if regions is None:
        print("FAIL: %s is missing with jet_regions" % LABEL)
        return 1
    interp = on["ticlTracksterInterpretations"]
    first = tags(regions.tracksters_collections)[:1]
    if tags(interp.tracksters_collections) != first:
        print("FAIL: the first input of %s is %s, the interpretation reads %s"
              % (LABEL, first, tags(interp.tracksters_collections)))
        ok = False
    if regions.linkingPSet.type.value() != "CLUEstering2D" or regions.regressionAndPid.value():
        print("FAIL: %s is not a CLUEstering2D linking without inference" % LABEL)
        ok = False
    for name, value in presets.JET_REGIONS.items():
        if getattr(regions.linkingPSet, name).value() != value.value():
            print("FAIL: %s.%s is %r, expected %r" % (LABEL, name, getattr(regions.linkingPSet, name).value(),
                                                     value.value()))
            ok = False
    regional = on["ticlCandidateRegional"]
    if (regional.regions.value() != LABEL
            or tags(regional.regionMembers) != tags(regions.tracksters_collections)
            or regional.regionCoordinates.value() != regions.linkingPSet.coordinates.value()
            or regional.regionMaxDistance.value() != regions.linkingPSet.maxDistance.value()):
        print("FAIL: ticlCandidateRegional does not read the jet regions with their inputs and reach")
        ok = False
    if interp.jetRegionTracksters.value() != LABEL:
        print("FAIL: ticlTracksterInterpretations does not read the jet regions")
        ok = False
    # Every module of the default preset is the same with jet_regions.
    for label, module in off.items():
        if label in on and on[label].dumpPython() != module.dumpPython() and label not in CONSUMERS:
            print("FAIL: jet_regions changes %s" % label)
            ok = False
    print("jet regions: %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


# The modules that read the jet regions with jet_regions.
CONSUMERS = {"ticlCandidateRegional", "ticlTracksterInterpretations"}

if __name__ == "__main__":
    sys.exit(main())
