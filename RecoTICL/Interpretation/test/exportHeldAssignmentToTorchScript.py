#!/usr/bin/env python3
"""Export the held-assignment network (state dict and normalisation) to one TorchScript file, for the device inference of
HeldAssignmentProducer.

The TorchScript module takes the raw features of the pairs (layer cluster, candidate), the layer cluster of each pair
and the number of layer clusters. It replaces the values that are not finite, applies the normalisation and the clip
to [-8, 8], and returns the probability of each pair and the probability of "none" of each layer cluster.

    python3 exportHeldAssignmentToTorchScript.py held_s1.pt held_norm.npz heldAssignment_s1.pt
"""

import argparse
import sys
from typing import Tuple

import numpy as np
import torch

HIDDEN = 128


class HeldAssignment(torch.nn.Module):
    """x [N, F] float32: raw features. g [N] int64: layer cluster of each pair, in [0, n). n: number of layer clusters.
    Output: p [N], the probability that the layer cluster belongs to the candidate of the pair, and q [n], the
    probability that it belongs to no candidate. For each layer cluster, the sum of p plus q is 1."""

    def __init__(self, nFeatures):
        super().__init__()
        silu = torch.nn.SiLU
        linear = torch.nn.Linear
        # normalisation of the inputs
        self.register_buffer("inputMean", torch.zeros(nFeatures))
        self.register_buffer("inputStd", torch.ones(nFeatures))
        # normalisation that the training stores in the state dict
        self.register_buffer("mean", torch.zeros(nFeatures))
        self.register_buffer("std", torch.ones(nFeatures))
        self.enc = torch.nn.Sequential(linear(nFeatures, HIDDEN), silu(), linear(HIDDEN, HIDDEN), silu())
        # The first layer of the pair reads the encoding of the pair and the context of its layer cluster. The part of
        # the context runs one time per layer cluster.
        self.pairEncoding = linear(HIDDEN, HIDDEN)
        self.pairContext = linear(2 * HIDDEN, HIDDEN, bias=False)
        self.pair = torch.nn.Sequential(silu(), linear(HIDDEN, HIDDEN // 2), silu(), linear(HIDDEN // 2, 1))
        self.none = torch.nn.Sequential(linear(2 * HIDDEN, HIDDEN // 2), silu(), linear(HIDDEN // 2, 1))

    def forward(self, x: torch.Tensor, g: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = ((torch.nan_to_num(x) - self.inputMean) / self.inputStd).clamp(-8.0, 8.0)
        q = self.enc(((x - self.mean) / self.std).clamp(-8.0, 8.0))
        # context of each layer cluster: mean and maximum of the encodings of its pairs
        count = torch.zeros(n, 1, device=x.device, dtype=q.dtype)
        count = count.index_add_(0, g, torch.ones(g.shape[0], 1, device=x.device, dtype=q.dtype)).clamp(min=1.0)
        mean = torch.zeros(n, q.shape[1], device=x.device, dtype=q.dtype).index_add_(0, g, q) / count
        index = g[:, None].expand_as(q)
        largest = torch.zeros_like(mean).scatter_reduce_(0, index, q, "amax", include_self=False)
        context = torch.cat([mean, largest], 1)
        pairLogit = self.pair(self.pairEncoding(q) + self.pairContext(context)[g])[:, 0]
        noneLogit = self.none(context)[:, 0]
        # softmax over the pairs of each layer cluster and "none"
        top = torch.full_like(noneLogit, -1e9).scatter_reduce_(0, g, pairLogit, "amax", include_self=True)
        top = torch.maximum(noneLogit, top)
        total = torch.exp(noneLogit - top).index_add(0, g, torch.exp(pairLogit - top[g]))
        logTotal = torch.log(total) + top
        return (pairLogit - logTotal[g]).exp(), (noneLogit - logTotal).exp()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stateDict", help="state dict of the network (.pt)")
    parser.add_argument("norm", help="normalisation of the inputs (.npz with mean and std)")
    parser.add_argument("output", help="TorchScript file to write")
    args = parser.parse_args()

    norm = np.load(args.norm)
    mean, std = norm["mean"], norm["std"]
    if mean.dtype != np.float32 or std.dtype != np.float32 or mean.shape != std.shape or mean.ndim != 1:
        sys.exit("the normalisation must be two float32 vectors of the same length")
    state = torch.load(args.stateDict, map_location="cpu")
    if state["enc.0.weight"].shape != (HIDDEN, len(mean)):
        sys.exit("the state dict and the normalisation have different numbers of features")

    # The training has one matrix for the first layer of the pair, with the columns of the encoding first.
    weight = state.pop("pair.0.weight")
    state["pairEncoding.weight"] = weight[:, :HIDDEN]
    state["pairEncoding.bias"] = state.pop("pair.0.bias")
    state["pairContext.weight"] = weight[:, HIDDEN:]
    for old, new in ((2, 1), (4, 3)):
        for name in ("weight", "bias"):
            state[f"pair.{new}.{name}"] = state.pop(f"pair.{old}.{name}")

    model = HeldAssignment(len(mean))
    # the CMSSW PyTorch has no NumPy bridge
    state["inputMean"] = torch.tensor(mean.tolist(), dtype=torch.float32)
    state["inputStd"] = torch.tensor(std.tolist(), dtype=torch.float32)
    model.load_state_dict(state, strict=True)
    model.eval()
    scripted = torch.jit.script(model)

    # The export is saved only if the probabilities of each layer cluster sum to 1 on random inputs.
    generator = torch.Generator().manual_seed(1)
    nClusters, nPairs = 100, 500
    x = torch.randn(nPairs, len(mean), generator=generator) * state["inputStd"] + state["inputMean"]
    g = torch.sort(torch.randint(nClusters, (nPairs,), generator=generator)).values
    with torch.no_grad():
        p, q = scripted(x, g, nClusters)
    closure = float((torch.zeros(nClusters).index_add(0, g, p) + q - 1.0).abs().max())
    if not closure < 1e-5:
        sys.exit(f"the probabilities do not sum to 1: largest difference {closure:.3g}")
    scripted.save(args.output)
    print(f"wrote {args.output}: {len(mean)} features, largest difference of the sum from 1: {closure:.3g}")


if __name__ == "__main__":
    main()
