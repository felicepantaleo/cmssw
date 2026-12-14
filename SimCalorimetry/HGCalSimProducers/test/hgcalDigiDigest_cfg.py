import FWCore.ParameterSet.Config as cms
import argparse
import sys

parser = argparse.ArgumentParser(prog=sys.argv[0], description="Hash of the HGCAL digis of each event")
parser.add_argument("--inputFiles", nargs="+", required=True, help="EDM files with HGCAL digis")
parser.add_argument("--dumpCells", action="store_true", help="write one line per cell")
parser.add_argument("--digest", default="hgcalDigiDigest.txt", help="digest file")
args = parser.parse_args()

process = cms.Process("DIGEST")
process.source = cms.Source("PoolSource", fileNames=cms.untracked.vstring(args.inputFiles))
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 100

process.hgcalDigiDigest = cms.EDAnalyzer("HGCalDigiDigest",
                                         fileName=cms.untracked.string(args.digest),
                                         dumpCells=cms.untracked.bool(args.dumpCells))
process.p = cms.Path(process.hgcalDigiDigest)
