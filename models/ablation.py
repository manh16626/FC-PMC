import torch
from torch.utils.data import DataLoader, RandomSampler

from models.conditional import Learner as Conditional
from models.proposed import Learner as Full
from network.conditional_adapter import ConditionalNet
from protocol import ABLATIONS


def require(check, message):
    if not check:
        raise ValueError(message)


class IdentityNet(ConditionalNet):
    def _append_block_task(self, block, size, task):
        super()._append_block_task(block, size, task)
        # delta=0 and right=0 at creation. Preserve RNG, shapes and auxiliary training.
        block.adaptmlp.conditions[-1].requires_grad_(False)


class Ablated(Full):
    def __init__(self, full_args, variant):
        change = ABLATIONS[variant]
        super().__init__(dict(full_args))
        self.variant = variant
        self.args.update(change)
        if variant == "identity":
            # No conditions exist yet. This also covers heads created during restore.
            require(type(self._network) is ConditionalNet, "Unexpected conditional network")
            self._network.__class__ = IdentityNet

    def assert_backbone(self, check_hash=True):
        super().assert_backbone(check_hash)
        if self.variant == "identity" and check_hash:
            for block in self._network.convnet.blocks:
                for transform in block.adaptmlp.conditions:
                    require(
                        not any(
                            p.requires_grad or p.grad is not None for p in transform.parameters()
                        )
                        and not torch.count_nonzero(transform.delta)
                        and not torch.count_nonzero(transform.right),
                        "Identity transform changed",
                    )

    def _initialize_current_head(self):
        if self.variant != "no_prototype":
            super()._initialize_current_head()

    def _get_alignment_loader(self, train_loader, data_manager):
        if self.variant != "unpaired":
            return super()._get_alignment_loader(train_loader, data_manager)
        # Two independently shuffled passes with TRAIN transforms. Give the sampler
        # its own RNG to leave training batches and old-context draws unchanged.
        generator = torch.Generator().manual_seed(1000 * self.args["train_seed"] + self._cur_task)
        sampler = RandomSampler(train_loader.dataset, generator=generator)
        return DataLoader(
            train_loader.dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=train_loader.num_workers,
        )

    def _stage2_compact_classifier(self, task_size, ca_epochs=5):
        if self.variant == "class_only":
            # RSIAT uses the same Gaussian sampling with class cross-entropy alone.
            return Conditional._stage2_compact_classifier(self, task_size, ca_epochs)
        return super()._stage2_compact_classifier(task_size, ca_epochs)
