"""Benchmark one combined input projection per sublayer, keeping separate optimizer states."""

from model import Attention, MLP


def enable_packing(model):
    modules = [layer for layer in model.modules() if isinstance(layer, (Attention, MLP))]
    if not modules:
        raise ValueError("no projections")
    for layer in modules:
        projections = (
            (layer.q_proj, layer.k_proj, layer.v_proj)
            if isinstance(layer, Attention)
            else (layer.gate_proj, layer.up_proj)
        )
        if any(p.bias is not None or p.in_features != projections[0].in_features for p in projections):
            raise ValueError("requires bias-free projections from the same input")
    for layer in modules:
        layer.pack_projections = True
    return model
