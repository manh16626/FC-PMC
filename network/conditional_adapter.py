"""RSIAT adapters with learned latent conditioning and oracle-free block contexts.

FACET-inspired, not a reproduction: original RSIAT ReLU/bottleneck/steering
are retained. T0 is imported exactly, then only auxiliary heads are calibrated.
"""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from network.classifier import SimpleContinualLinear
from network.vision_transformer_adapter import Adapter, Block
from utils.inc_net import SimpleVitNet


class LatentCondition(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        if not isinstance(width, int) or not isinstance(rank, int) or not 0 < rank <= width:
            raise ValueError(
                "Condition rank must be a positive integer no larger than adapter width"
            )
        self.delta = nn.Parameter(torch.zeros(width))
        self.left = nn.Parameter(torch.randn(width, rank) * 0.01)
        self.right = nn.Parameter(torch.zeros(width, rank))

    def forward(self, z):
        return z * (1 + self.delta) + (z @ self.left) @ self.right.T


class ConditionalAdapter(Adapter):
    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == "in":
            x = self.adapter_layer_norm_before(x)
        down = self.non_linear_func(self.down_proj(x))
        context = self._active_context
        if context is None:
            raise RuntimeError("Block must set the adapter context for this forward")
        if context.ndim != 1 or len(context) != len(x) or context.dtype != torch.long:
            raise ValueError("One integer context is required per image")
        if bool((context < 0).any()) or bool((context >= len(self.conditions)).any()):
            raise ValueError("Context references an unseen task")
        # index_copy preserves gradients; every image retains all patch tokens.
        transformed = torch.zeros_like(down)
        for task, transform in enumerate(self.conditions):
            indices = (context == task).nonzero(as_tuple=True)[0]
            if indices.numel():
                transformed = transformed.index_copy(
                    0, indices, transform(down.index_select(0, indices))
                )
        transformed = F.dropout(transformed, p=self.dropout, training=self.training)
        up = self.up_proj(transformed) * self.scale
        if self.adapter_layernorm_option == "out":
            up = self.adapter_layer_norm_before(up)
        return up + residual if add_residual else up


def entropy_context(logits, sizes, scale):
    if logits.ndim != 2 or not sizes or any(n < 2 for n in sizes) or sum(sizes) != logits.shape[1]:
        raise ValueError("Context classifier dimensions or class sizes are invalid")
    # Fixed scale, normalized for unequal task cardinalities; no input labels.
    entropies = []
    for group in logits.detach().split(sizes, dim=1):
        logp = F.log_softmax(scale * group, dim=1)
        entropies.append(-(logp.exp() * logp).sum(1) / torch.log(group.new_tensor(group.shape[1])))
    return torch.stack(entropies, 1).argmin(1)


class ConditionalBlock(Block):
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        auxiliary = self.auxiliary(x[:, 0])["logits"]
        self._last_auxiliary = auxiliary
        task = self._forced_context
        context = (
            torch.full((len(x),), task, dtype=torch.long, device=x.device)
            if task is not None
            else entropy_context(auxiliary, self._task_sizes, self._context_scale)
        )
        self._last_context = context.detach()
        self.adaptmlp._active_context = context
        try:
            adapt = self.adaptmlp(x, add_residual=False)
        finally:
            self.adaptmlp._active_context = None
        residual = x
        x = self.mlp_drop(self.act(self.fc1(self.norm2(x))))
        x = self.drop_path(self.mlp_drop(self.fc2(x)))
        # Keep the original Block's addition order, including fp32 rounding.
        return residual + (x + adapt)


class ConditionalNet(SimpleVitNet):
    def __init__(self, args, pretrained=True):
        super().__init__(dict(args, model_name="adapter"), pretrained)
        self.condition_rank = args["condition_rank"]
        self.condition_seed = args["condition_seed"]
        self.context_scale = args["scale"]
        self.conditioning_installed = False

    def _append_block_task(self, block, size, task):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                self.condition_seed + 100 * task + block.layer_id
            )
            condition = LatentCondition(block.adaptmlp.down_size, self.condition_rank)
            if task == 0:
                auxiliary = SimpleContinualLinear(self.feature_dim, size)
            else:
                block.auxiliary.update(size, freeze_old=True)
        parameter = block.adaptmlp.down_proj.weight
        block.adaptmlp.conditions.append(
            condition.to(device=parameter.device, dtype=parameter.dtype)
        )
        if task == 0:
            block.auxiliary = auxiliary.to(device=parameter.device, dtype=parameter.dtype)
        block._task_sizes.append(size)

    def install_conditioning(self, first_size):
        if self.conditioning_installed or self.fc is None or len(self.fc.heads) != 1:
            raise ValueError("Install conditioning once, after importing the original T0")
        for block in self.convnet.blocks:
            if type(block) is not Block or type(block.adaptmlp) is not Adapter:
                raise TypeError("Only original parallel RSIAT Adapter/Block is supported")
            if block.config.ffn_option != "parallel":
                raise ValueError("Parallel adapters required")
            # Preserve every original parameter name/tensor. State-only checkpoints
            # rebuild these classes before strict loading; no pickled modules.
            block.__class__ = ConditionalBlock
            block.adaptmlp.__class__ = ConditionalAdapter
            block.adaptmlp.conditions = nn.ModuleList()
            block.adaptmlp._active_context = None
            block._forced_context = None
            block._last_auxiliary = block._last_context = None
            block._task_sizes = []
            block._context_scale = self.context_scale
            self._append_block_task(block, first_size, 0)
        self.conditioning_installed = True

    def update_fc(self, size, freeze_old=False):
        super().update_fc(size, freeze_old=freeze_old)
        if self.conditioning_installed:
            for block in self.convnet.blocks:
                self._append_block_task(block, size, len(self.fc.heads) - 1)

    @contextmanager
    def context(self, task):
        if task is not None and (not isinstance(task, int) or not 0 <= task < len(self.fc.heads)):
            raise ValueError("Cannot force an unseen task")
        values = [b._forced_context for b in self.convnet.blocks]
        try:
            for block in self.convnet.blocks:
                block._forced_context = task
            yield
        finally:
            for block, value in zip(self.convnet.blocks, values):
                block._forced_context = value

    def clear_runtime(self):
        for block in self.convnet.blocks:
            block._last_auxiliary = block._last_context = None
            block.adaptmlp._active_context = None

    def auxiliary_loss(self, targets, known, scale, margin):
        from utils.loss import CosineMarginLoss

        criterion = CosineMarginLoss(s=scale, m=margin)
        return torch.stack(
            [criterion(b._last_auxiliary[:, known:], targets - known) for b in self.convnet.blocks]
        ).mean()

    def core_state(self):
        return {
            k: v
            for k, v in self.state_dict().items()
            if ".auxiliary." not in k and ".conditions." not in k
        }

    def frozen_backbone_state(self):
        return {
            k: v
            for k, v in self.convnet.state_dict().items()
            if ".adaptmlp." not in k and ".auxiliary." not in k
        }
