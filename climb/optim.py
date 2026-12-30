"""Reduce Python launch overhead without rewriting the upstream optimizer."""
import torch


class OptimizerStep:
    """Use the original Muon update with optional capture of the LR-independent portion.

    Keep static gradient storage alive as long as the graph. The standard fused AdamW and
    the final two operations remain eager when dynamic=True. With dynamic=False
    the graph covers only the constant-LR plateau. Never save a graph in a training checkpoint.
    """

    def __init__(self, opts, capture, dynamic=False):
        self.muon, self.adam = opts
        self.capture = capture or dynamic
        self.dynamic = dynamic
        self.pending = []
        self.replayed = False
        self.eager_steps = 0
        self.graph = None
        self.params = [p for g in self.muon.param_groups for p in g["params"]]

    def __call__(self):
        stable = all(g["lr"] == g["base_lr"] for g in self.muon.param_groups)
        self.replayed = self.capture and (stable or self.dynamic) and self.eager_steps >= 2
        if self.replayed:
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
                        if self.dynamic:
                            self.muon.step(pending_updates=self.pending)
                        else:
                            self.muon.step()
                finally:
                    for p, g in zip(self.params, grads):
                        p.grad = g
            else:
                torch._foreach_copy_(self.static, grads)
            self.graph.replay()
            if self.dynamic:
                if len(self.pending) != len(self.params):
                    raise ValueError("incomplete deferred update")
                with torch.no_grad():
                    for group, param, update, mask in self.pending:
                        lr = group["lr"]
                        param.addcmul_(param, mask, value=-lr * group["weight_decay"])
                        param.add_(update, alpha=-lr)
        else:
            self.muon.step()
            self.eager_steps += 1
        self.adam.step()
