"""Recompute activations with the context used during the forward pass."""

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from network.conditional_adapter import ConditionalBlock
from network.vision_transformer_adapter import Block


def bounded_displacement(self, before, after, means, sigma):
    """Same released SSCA calculation, one class at a time to bound CPU RAM.

    The complete image/feature reduction for each class is unchanged. Omni's
    original all-class tiled arrays can otherwise allocate tens of GiB.
    """
    from models.base import BaseLearner

    if not len(means):
        raise ValueError("SSCA requires previously seen classes")
    return np.concatenate(
        [
            BaseLearner.displacement(self, before, after, means[i : i + 1], sigma)
            for i in range(len(means))
        ],
        axis=0,
    )


class CheckpointBlock(Block):
    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(
                lambda value: Block.forward(self, value),
                x,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return Block.forward(self, x)


class CheckpointConditionalBlock(ConditionalBlock):
    def forward(self, x):
        if not self.training or not torch.is_grad_enabled():
            return ConditionalBlock.forward(self, x)
        forced = self._forced_context

        def forward(value):
            previous = self._forced_context
            self._forced_context = forced
            try:
                return ConditionalBlock.forward(self, value)
            finally:
                self._forced_context = previous

        return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=True)


def enable_recomputation(network):
    for block in network.convnet.blocks:
        if type(block) is Block:
            block.__class__ = CheckpointBlock
        elif type(block) is ConditionalBlock:
            block.__class__ = CheckpointConditionalBlock
        elif type(block) not in (CheckpointBlock, CheckpointConditionalBlock):
            raise TypeError("Only the original RSIAT blocks are supported")
