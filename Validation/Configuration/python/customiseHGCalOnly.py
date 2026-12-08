import FWCore.ParameterSet.Config as cms


def customiseHGCalOnly(process):
    ## avoid crash due to missing track collection in HGCalOnly workflows
    process.trackingParticleGsfTrackAssociation.ignoremissingtrackcollection = cms.untracked.bool(True)
    ## an HGCAL-only job makes no TICL candidates
    if hasattr(process, "hgcalValidator"):
        process.hgcalValidator.doCandidatesPlots = cms.untracked.bool(False)
    return process
