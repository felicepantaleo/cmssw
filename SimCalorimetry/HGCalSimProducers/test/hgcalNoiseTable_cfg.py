# HGCAL digis from noise only: EmptySource events, no sim hits, so every digi comes from the noise table.
import FWCore.ParameterSet.Config as cms
import argparse
import sys
from Configuration.Eras.Era_Phase2C26I13M9_cff import Phase2C26I13M9
from Configuration.ProcessModifiers.eventSeededRandomNumbers_cff import eventSeededRandomNumbers

parser = argparse.ArgumentParser(prog=sys.argv[0], description="HGCAL digis from noise only")
parser.add_argument("--streams", type=int, default=1, help="number of streams and threads")
parser.add_argument("--events", type=int, default=8, help="number of events")
parser.add_argument("--noiseTableFromJobSeed", action=argparse.BooleanOptionalAction, default=None,
                    help="fill the noise table from the job seed; without the option, eventSeededRandomNumbers sets it")
parser.add_argument("--digest", default="hgcalNoiseDigest.txt", help="digest file")
args = parser.parse_args()

process = cms.Process("DIGI", Phase2C26I13M9, eventSeededRandomNumbers)
process.load("Configuration.StandardSequences.Services_cff")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.load("Configuration.Geometry.GeometryExtendedRun4D128Reco_cff")
process.load("Configuration.StandardSequences.MagneticField_cff")
process.load("Configuration.StandardSequences.FrontierConditions_GlobalTag_cff")
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, "auto:phase2_realistic_T35", "")

process.options.numberOfThreads = args.streams
process.options.numberOfStreams = args.streams
# 8 events in 2 lumis of 4: with 4 streams, the streams start with different events.
process.source = cms.Source("EmptySource", numberEventsInLuminosityBlock=cms.untracked.uint32(4))
process.maxEvents.input = args.events
# The digitizers report the missing sim hits of every event.
process.MessageLogger.cerr.threshold = "WARNING"
process.MessageLogger.suppressError = cms.untracked.vstring("mix")

process.load("SimGeneral.MixingModule.mixNoPU_cfi")
process.mix.digitizers = cms.PSet(hgceeDigitizer=process.mix.digitizers.hgceeDigitizer,
                                  hgchefrontDigitizer=process.mix.digitizers.hgchefrontDigitizer,
                                  hgchebackDigitizer=process.mix.digitizers.hgchebackDigitizer)
process.mix.mixObjects = cms.PSet()
# The aliases of the other digitizers have no products.
for alias in list(process.aliases_()):
    delattr(process, alias)

if args.noiseTableFromJobSeed is not None:
    for digitizer in (process.mix.digitizers.hgceeDigitizer, process.mix.digitizers.hgchefrontDigitizer,
                      process.mix.digitizers.hgchebackDigitizer):
        digitizer.noiseTableFromJobSeed = args.noiseTableFromJobSeed

process.hgcalDigiDigest = cms.EDAnalyzer("HGCalDigiDigest",
                                         digis=cms.VInputTag(cms.InputTag("mix", "HGCDigisEE"),
                                                             cms.InputTag("mix", "HGCDigisHEfront"),
                                                             cms.InputTag("mix", "HGCDigisHEback")),
                                         fileName=cms.untracked.string(args.digest))
process.p = cms.Path(process.mix + process.hgcalDigiDigest)
