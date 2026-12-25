# customiseHeldAssignment on a process with ticlCandidate: HeldAssignmentProducer is built with its model on the
# backend of the arguments (default serial_sync), ticlCandidate is built with the moves, and the customise functions
# keep their contract.
import argparse
import sys

import FWCore.ParameterSet.Config as cms
from RecoTICL.Configuration.customiseHeldAssignment import customiseHeldAssignment
from RecoTICL.Configuration.customiseTICLv6HGCalWorkingPoint import customiseTICLv6HGCalWorkingPoint
from RecoTICL.Interpretation.ticlCandidateArbitrationProducer_cfi import ticlCandidateArbitrationProducer as _arbitration

_parser = argparse.ArgumentParser(prog=sys.argv[0], description="customiseHeldAssignment and HeldAssignmentProducer")
_parser.add_argument("--accelerators", default="cpu", help="process.options.accelerators, comma-separated")
_parser.add_argument("--backend", default="serial_sync", help="Alpaka backend of ticlHeldAssignment")
_args = _parser.parse_args()


def _mustRaise(function, process):
    before = process.dumpPython()
    try:
        function(process)
    except RuntimeError:
        assert process.dumpPython() == before, "the process changed before the error"
        return
    raise AssertionError(function.__name__ + " did not raise")


# A process without the modules stays as it is.
_other = cms.Process("OTHER")
_before = _other.dumpPython()
assert customiseHeldAssignment(_other) is _other and customiseTICLv6HGCalWorkingPoint(_other) is _other
assert _other.dumpPython() == _before

# A process with only a part of the modules is refused before any change.
_part = cms.Process("PART")
_part.ticlCandidate = _arbitration.clone()
_mustRaise(customiseHeldAssignment, _part)
_mustRaise(customiseTICLv6HGCalWorkingPoint, _part)

process = cms.Process("TEST")
process.source = cms.Source("EmptySource")
process.maxEvents.input = 0
process.options.accelerators = _args.accelerators.split(",")
process.load("Configuration.StandardSequences.Accelerators_cff")
process.load("PhysicsTools.ONNXRuntime.ONNXService_cfi")
process.ticlCandidate = _arbitration.clone()
process.ticlCandidateTask = cms.Task(process.ticlCandidate)
process = customiseHeldAssignment(process)
process.ticlHeldAssignment.alpaka = cms.untracked.PSet(backend=cms.untracked.string(_args.backend))

assert process.ticlCandidate.heldAssignment.getModuleLabel() == "ticlHeldAssignment"
assert process.ticlCandidateBeforeMoves.heldAssignment.getModuleLabel() == ""
assert process.ticlHeldAssignment.candidates.getModuleLabel() == "ticlCandidateBeforeMoves"
assert process.ticlHeldAssignment.minConfidence.value() == 0.5
# ticlHeldAssignment keeps its inputs when the inputs of ticlCandidate change after the call.
assert process.ticlHeldAssignment.layerClusters is not process.ticlCandidate.layerClusters

# A second call changes only minConfidence.
_first = process.dumpPython()
process = customiseHeldAssignment(process, 0.)
assert process.ticlHeldAssignment.minConfidence.value() == 0.
assert process.ticlCandidateBeforeMoves.heldAssignment.getModuleLabel() == ""
process.ticlHeldAssignment.minConfidence = 0.5
assert process.dumpPython() == _first

process.p = cms.Path(process.ticlCandidateBeforeMoves + process.ticlHeldAssignment + process.ticlCandidate)
