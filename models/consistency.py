"""Feature consistency under a shared earlier context and current-task contrastive loss."""

import torch
from torch.nn import functional as F

from models.conditional import Learner as ConditionalLearner
from utils.contrastive import supervised_contrastive_loss
from utils.loss import CosineMarginLoss
from utils.rng_state import preserve_rng_and_modes


class Learner(ConditionalLearner):
    def __init__(self, args):
        if args.get("contrastive_weight") != 0.1 or args.get("contrastive_temperature") != 0.1:
            raise ValueError("This run fixes contrastive weight and temperature to 0.1")
        super().__init__(args)

    def _compute_rt_loss(self, inputs, targets, epoch=None, warmup_epoch=10):
        task = self._cur_task
        with self._network.context(task):
            features = self._network.extract_vector(inputs)
        logits = self._network.fc(features)["logits"]
        criterion = CosineMarginLoss(s=self.args["scale"], m=self.args["margin"])
        classification = criterion(logits[:, self._known_classes :], targets - self._known_classes)
        classification = classification + self.args[
            "auxiliary_weight"
        ] * self._network.auxiliary_loss(
            targets, self._known_classes, self.args["scale"], self.args["margin"]
        )
        classification = classification + self.args[
            "contrastive_weight"
        ] * supervised_contrastive_loss(features, targets, self.args["contrastive_temperature"])

        previous = self._previous_context
        if task <= 0 or previous is None or not 0 <= previous < task:
            raise ValueError("One previous context must be sampled for the minibatch")
        with preserve_rng_and_modes(self._network):
            self._network.eval()
            with self._network.context(previous):
                conditional = self._network.extract_vector(inputs)
        with torch.no_grad(), self.old_network_module_ptr.context(previous):
            reference = self.old_network_module_ptr.extract_vector(inputs)
        steering = self._inc_loss(conditional, reference)
        consistency = (
            (F.normalize(conditional, dim=1) - F.normalize(reference, dim=1)).square().sum(1).mean()
        )
        return (
            logits,
            classification,
            steering + self.args["condition_consistency_weight"] * consistency,
        )
