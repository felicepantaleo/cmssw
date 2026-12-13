#!/usr/bin/env python3
"""Export the PFN energy regression (RecoHGCal/TICL/data/ticlv5/onnx_models/PFN/linking/energy_v1.onnx) to TorchScript,
for the device regression of TracksterPFNRegressionProducer.

The TorchScript module is the ONNX graph op for op, with the weights read from the ONNX file. Its input is the "input"
tensor of TracksterInferenceByPFN, [N, 50, 10, 7]; the model reads channels 0 to 2 and not "input_tr_features". The
export is saved only if the module reproduces onnxruntime on random inputs.

    python3 exportPFNEnergyToTorchScript.py energy_v1.onnx energy_v1.pt
"""

import argparse
import sys

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import numpy_helper


def _tensor(array):
    # the CMSSW PyTorch has no NumPy bridge
    return torch.tensor(array.tolist(), dtype=torch.float32)


class PFNEnergy(torch.nn.Module):
    """Input [N, 50, 10, 7]: the layer-cluster image of TracksterInferenceByPFN. Output [N, 1]: the energy."""

    def __init__(self, init):
        super().__init__()
        w = lambda layer, kind: _tensor(init["energy_model_wrapper/%s/%s/ReadVariableOp:0" % (layer, kind)])
        convs = []
        for name, padding in (("conv1", (2, 0)), ("conv2", (1, 1)), ("conv3", (1, 1))):
            weight = w(name, "Conv2D")
            conv = torch.nn.Conv2d(weight.shape[1], weight.shape[0], tuple(weight.shape[2:]), padding=padding)
            with torch.no_grad():
                conv.weight.copy_(weight)
                conv.bias.copy_(w(name, "BiasAdd"))
            convs.append(conv)
        self.convs = torch.nn.ModuleList(convs)
        denses = []
        for name in ("dense1", "dense2", "dense_er1", "dense_er2", "enreg_output_raw"):
            weight = w(name, "MatMul")
            dense = torch.nn.Linear(weight.shape[0], weight.shape[1])
            with torch.no_grad():
                dense.weight.copy_(weight.t())
                dense.bias.copy_(w(name, "BiasAdd"))
            denses.append(dense)
        self.hidden = torch.nn.ModuleList(denses[:-1])
        self.output = denses[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :, :, :3].permute(0, 3, 1, 2)
        for conv in self.convs:
            h = torch.relu(conv(h))
        h = h.permute(0, 2, 3, 1).reshape(-1, 1500)
        for dense in self.hidden:
            h = torch.relu(dense(h))
        return self.output(h)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("onnx")
    parser.add_argument("output")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    graph = onnx.load(args.onnx).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    module = torch.jit.script(PFNEnergy(init).eval())

    # Images with the empty slots of real tracksters: energies of a few GeV in a part of the slots, eta, phi and
    # positions in the HGCAL range.
    rng = np.random.default_rng(1)
    x = np.zeros((args.rows, 50, 10, 7), dtype=np.float32)
    filled = rng.random((args.rows, 50, 10)) < 0.3
    values = np.stack([rng.exponential(2.0, filled.shape), rng.uniform(1.5, 3.0, filled.shape),
                       rng.uniform(-np.pi, np.pi, filled.shape), rng.uniform(-150, 150, filled.shape),
                       rng.uniform(-150, 150, filled.shape), rng.uniform(320, 520, filled.shape),
                       rng.integers(1, 40, filled.shape)], axis=-1).astype(np.float32)
    x[filled] = values[filled]
    features = np.zeros((args.rows, 7), dtype=np.float32)

    session = onnxruntime.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    reference = session.run(["enreg_output"], {"input": x, "input_tr_features": features})[0]
    with torch.no_grad():
        result = np.array(module(_tensor(x)).tolist(), dtype=np.float32)
    relative = np.abs(result - reference) / np.maximum(np.abs(reference), 1e-6)
    print("rows %d  max relative difference %.3g  median %.3g" % (args.rows, relative.max(), np.median(relative)))
    if not relative.max() < args.tolerance:
        print("not saved: the difference is above %g" % args.tolerance)
        return 1
    module.save(args.output)
    print("saved", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
