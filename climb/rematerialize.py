"""Optional activation recomputation for the compiled pretraining loss."""

import math

import torch


def budget(value):
    x = float(value)
    if not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("activation budget must be between 0 and 1")
    return x


def add_argument(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recompute-mlp",
        action="store_true",
        help="Checkpoint only the feed-forward layers",
    )
    mode.add_argument(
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


def checkpoint_feed_forward(model):
    """Recompute only the gated MLP on backward, leaving the attention and residual paths alone."""
    from torch.utils.checkpoint import checkpoint

    from model import MLP

    modules = [m for m in model.modules() if isinstance(m, MLP)]
    if not modules or any(getattr(m, "_recompute", False) for m in modules):
        raise ValueError("expected fresh feed-forward modules")

    def wrapped(original):
        def forward(x):
            return checkpoint(original, x, use_reentrant=False, preserve_rng_state=False)

        return forward

    for m in modules:
        # Use the original bound function. Replacing a module with a wrapper would
        # change the names saved in checkpoints and break optimizer restoration.
        m.forward = wrapped(m.forward)
        m._recompute = True
    return model
