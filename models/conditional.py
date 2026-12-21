"""Conditional latent adapters + RSIAT steering + original head-only CA."""

import copy
import logging
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.rsiat import Learner as RSIAT
from network.conditional_adapter import ConditionalNet
from utils.hashes import tensor_state_hash
from utils.rng_state import preserve_rng_and_modes

logger = logging.getLogger(__name__)


class Learner(RSIAT):
    def __init__(self, args):
        from models.base import BaseLearner
        from models.rsiat import RS_Loss

        BaseLearner.__init__(self, args)
        self.args = args
        self._network = ConditionalNet(args, True)
        self.batch_size, self.init_lr = args["batch_size"], args["init_lr"]
        self.weight_decay, self.min_lr = args["weight_decay"], args["min_lr"]
        self.logit_norm = self.tuned_epochs = self.old_ae = None
        self.rs_loss_func = RS_Loss(args["alpha"], args["rs_margin"])
        self._task_audits = []
        self._previous_context = None
        self._reference = None
        self._frozen_hash = None
        self.auxiliary_calibrated = False
        self._t0_calibration_seconds = None

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.eval()
        self._network.clear_runtime()
        self._network.zero_grad(set_to_none=True)
        if self.old_ae is not None:
            self.old_ae.zero_grad(set_to_none=True)
        self._old_network = copy.deepcopy(self._network).freeze()
        self.old_network_module_ptr = self._old_network
        self.assert_backbone()

    def assert_backbone(self, check_hash=True):
        if (
            check_hash
            and tensor_state_hash(self._network.frozen_backbone_state()) != self._frozen_hash
        ):
            raise ValueError("Frozen pretrained backbone changed")
        for name, parameter in self._network.convnet.named_parameters():
            if (
                ".adaptmlp." not in name
                and ".auxiliary." not in name
                and (parameter.requires_grad or parameter.grad is not None)
            ):
                raise ValueError("Backbone unexpectedly trainable")

    def calibrate_t0_auxiliary(self, manager):
        if self._cur_task != 0 or self.auxiliary_calibrated:
            raise ValueError("Calibrate auxiliary heads exactly once, on current T0 data")
        started = time.monotonic()
        before = tensor_state_hash(self._network.core_state())
        flags = [(p, p.requires_grad) for p in self._network.parameters()]
        self._network.requires_grad_(False)
        for block in self._network.convnet.blocks:
            block.auxiliary.requires_grad_(True)
        parameters = [p for p in self._network.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            parameters, lr=self.init_lr, momentum=0.9, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.args["init_epochs"]
        )
        dataset = manager.get_dataset(np.arange(self._total_classes), source="train", mode="train")
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.args.get("workers", 8),
        )
        # Keep the random sequence for task one aligned with RSIAT.
        with preserve_rng_and_modes(self._network):
            self._network.eval()
            for epoch in range(self.args["init_epochs"]):
                for _, images, targets in loader:
                    images, targets = images.to(self._device), targets.to(self._device)
                    optimizer.zero_grad(set_to_none=True)
                    for start in range(0, len(images), self.args["micro_batch_size"]):
                        stop = start + self.args["micro_batch_size"]
                        with self._network.context(0):
                            self._network.extract_vector(images[start:stop])
                        loss = self._network.auxiliary_loss(
                            targets[start:stop], 0, self.args["scale"], self.args["margin"]
                        )
                        self._backward(loss, min(stop, len(images)) - start, len(images))
                    self._check_gradients(parameters)
                    optimizer.step()
                    self._network.clear_runtime()
                scheduler.step()
                logger.info(
                    "T0 auxiliary calibration epoch %d/%d; original encoder/head frozen",
                    epoch + 1,
                    self.args["init_epochs"],
                )
        self._network.zero_grad(set_to_none=True)
        for p, value in flags:
            p.requires_grad_(value)
        if tensor_state_hash(self._network.core_state()) != before:
            raise ValueError("Auxiliary calibration changed original T0 weights")
        self.auxiliary_calibrated = True
        self._t0_calibration_seconds = time.monotonic() - started
        logger.info(
            "T0 auxiliary-only calibration complete: elapsed_seconds=%.3f; original core unchanged",
            self._t0_calibration_seconds,
        )
        self.after_task()

    @staticmethod
    def _backward(loss, count, total):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite conditional loss")
        (loss * (count / total)).backward()

    @staticmethod
    def _check_gradients(parameters):
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError("Non-finite conditional gradients")

    def _get_alignment_loader(self, train_loader, data_manager):
        # Keep the same view and order for both encoders.
        dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source="train", mode="test"
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.args.get("workers", 8),
        )

    def extract_features(self, loader, model, unused):
        if getattr(self, "_alignment_before", False):
            # Route with the old network before the new auxiliary head can change the path.
            model = self.old_network_module_ptr
            self._alignment_before = False
            logger.info(
                "SSCA reference uses previous predicted-context network with %d tasks",
                len(model.fc.heads),
            )
        model.eval()
        embeddings, labels = [], []
        with torch.no_grad():
            for _, images, targets in loader:
                embeddings.append(model.extract_vector(images.to(self._device)).cpu())
                labels.append(targets.cpu())
        model.clear_runtime()
        return torch.cat(embeddings), torch.cat(labels)

    def incremental_train(self, manager):
        if not self.auxiliary_calibrated:
            raise ValueError("T0 auxiliary calibration required before incremental training")
        started = time.monotonic()
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)
        old_covariances = self._class_covs.clone()
        old_aux = {
            k: v.detach().clone()
            for k, v in self._network.state_dict().items()
            if ".auxiliary." in k
        }
        self._alignment_before = True
        super().incremental_train(manager)
        if self._alignment_before:
            raise ValueError("Missing previous-context SSCA reference extraction")
        self.assert_backbone()
        if not torch.equal(old_covariances, self._class_covs[: self._known_classes]):
            raise ValueError("Old covariance changed outside declared mean-only SSCA")
        if any(
            not torch.equal(value, self._network.state_dict()[name])
            for name, value in old_aux.items()
        ):
            raise ValueError("Frozen previous auxiliary head changed")
        self._task_audits.append(
            {
                "task": self._cur_task,
                "frozen_backbone_hash": self._frozen_hash,
                "old_auxiliary_unchanged": True,
                "old_covariances_unchanged": True,
                "alignment_reference_contexts": self._cur_task,
                "elapsed_seconds": time.monotonic() - started,
                "total_parameters": sum(p.numel() for p in self._network.parameters()),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self._device)
                if self._device.type == "cuda"
                else 0,
            }
        )
        logger.info("Conditional task audit: %s", self._task_audits[-1])

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, warmup_epoch):
        parameters = [
            p for group in optimizer.param_groups for p in group["params"] if p.requires_grad
        ]
        for epoch in range(self.tuned_epochs):
            self._network.train()
            total_loss = correct = total = 0
            context_counts = [0] * self._cur_task
            for _, images, targets in train_loader:
                images, targets = images.to(self._device), targets.to(self._device)
                self._previous_context = int(torch.randint(self._cur_task, ()).item())
                context_counts[self._previous_context] += 1
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, len(images), self.args["micro_batch_size"]):
                    stop = min(start + self.args["micro_batch_size"], len(images))
                    logits, ce, rt = self._compute_rt_loss(
                        images[start:stop], targets[start:stop], epoch, warmup_epoch
                    )
                    loss = ce + rt
                    self._backward(loss, stop - start, len(images))
                    total_loss += float(loss.detach()) * (stop - start)
                    correct += int((logits.detach().argmax(1) == targets[start:stop]).sum())
                    total += stop - start
                    self._network.clear_runtime()
                    self.old_network_module_ptr.clear_runtime()
                self._check_gradients(parameters)
                optimizer.step()
                self.assert_backbone(check_hash=False)
            scheduler.step()
            score = self._compute_accuracy(self._network, test_loader)
            logger.info(
                "Conditional Task %d Epoch %d/%d => Loss %.4f, Train_accy %.2f, Test_accy %.2f; old_context_batches=%s",
                self._cur_task,
                epoch + 1,
                self.tuned_epochs,
                total_loss / total,
                100 * correct / total,
                score,
                context_counts,
            )
        self._previous_context = None
        self._network.zero_grad(set_to_none=True)
        self.old_ae.zero_grad(set_to_none=True)

    def _stage2_compact_classifier(self, task_size, ca_epochs=5):
        before = tensor_state_hash(self._network.convnet.state_dict())
        super()._stage2_compact_classifier(task_size, ca_epochs)
        if tensor_state_hash(self._network.convnet.state_dict()) != before:
            raise ValueError("CA changed conditional adapter or context classifiers")
        self._network.zero_grad(set_to_none=True)

    def _eval_cnn(self, loader):
        result = super()._eval_cnn(loader)
        self._network.clear_runtime()
        return result
