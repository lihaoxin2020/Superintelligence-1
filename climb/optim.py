"""Reduce Python launch overhead without rewriting the upstream optimizer."""
import torch


class OptimizerStep:
    """Use an exact capture of the existing Muon update only on the constant-LR plateau.

    Keep static gradient storage alive as long as the graph. The standard fused AdamW and
    every warmup or cooldown step remain eager. Never save a graph in a training checkpoint.
    """

    def __init__(self, opts, capture):
        self.muon, self.adam = opts
        self.capture = capture
        self.eager_steps = 0
        self.graph = None
        self.params = [p for g in self.muon.param_groups for p in g["params"]]

    def __call__(self):
        stable = all(g["lr"] == g["base_lr"] for g in self.muon.param_groups)
        if self.capture and stable and self.eager_steps >= 2:
            grads = [p.grad for p in self.params]
            if any(g is None for g in grads):
                raise ValueError("all Muon gradients must be present for graph replay")
            if self.graph is None:
                # The graph sees these permanent buffers, independent of set_to_none on later steps.
                self.static = [g.detach().clone() for g in grads]
                self.graph = torch.cuda.CUDAGraph()
                try:
                    for p, g in zip(self.params, self.static):
                        p.grad = g
                    with torch.cuda.graph(self.graph):
                        self.muon.step()
                finally:
                    for p, g in zip(self.params, grads):
                        p.grad = g
            else:
                torch._foreach_copy_(self.static, grads)
            self.graph.replay()
        else:
            self.muon.step()
            self.eager_steps += 1
        self.adam.step()
