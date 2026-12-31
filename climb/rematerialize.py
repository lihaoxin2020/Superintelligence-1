"""Optional activation recomputation for the compiled pretraining loss."""

import math

import torch


def budget(value):
    x = float(value)
    if not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("activation budget must be between 0 and 1")
    return x


def add_argument(parser):
    parser.add_argument(
        "--activation-budget",
        type=budget,
        help="Ask torch.compile to recompute activations. Fraction of its default activation budget",
    )


def with_budget(loss_sum, ratio):
    if ratio is None:
        return loss_sum
    fraction = budget(ratio)

    def loss(inputs, labels, blocks):
        with torch.autograd.graph.region_activation_memory_budget(fraction):
            return loss_sum(inputs, labels, blocks)

    return loss
