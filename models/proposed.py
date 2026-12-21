"""Feature consistency, paired mean correction and classifier alignment."""

import logging

import numpy as np
import torch
from torch import nn, optim
from torch.distributions import MultivariateNormal
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.consistency import Learner as ContrastiveLearner
from utils.averaging import AveragingScheduler, TailParameterAverage
from utils.hashes import tensor_state_hash
from utils.memory import bounded_displacement
from utils.prototype_head import cosine_prototype_directions
from utils.rng_state import preserve_rng_and_modes

logger = logging.getLogger(__name__)


def task_ca_loss(logits, targets, size):
    if (
        logits.ndim != 2
        or targets.ndim != 1
        or len(logits) != len(targets)
        or size < 2
        or logits.shape[1] % size
        or logits.shape[1] < 2 * size
        or not len(targets)
        or targets.min() < 0
        or targets.max() >= logits.shape[1]
    ):
        raise ValueError("Invalid uniform task partition for task-aware CA")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite CA logits")
    class_ce = F.cross_entropy(logits, targets)
    task_ce = F.cross_entropy(
        torch.logsumexp(logits.reshape(len(targets), -1, size), 2), targets // size
    )
    return class_ce + task_ce, class_ce.detach(), task_ce.detach()


class Learner(ContrastiveLearner):
    displacement = bounded_displacement

    def __init__(self, args):
        if (
            args.get("tail_average_epochs") != 5
            or args["inc_epochs"] < 5
            or args.get("prototype_init_tasks") != "incremental"
            or args.get("task_ca_weight") != 1.0
            or args["init_cls"] != args["increment"]
        ):
            raise ValueError("Expected the FC-PMC schedule with uniform task sizes")
        super().__init__(args)
        self._prototype_initialized_task = 0

    def _train(self, train_loader, test_loader):
        if self._cur_task > 0:
            self._initialize_current_head()
        return super()._train(train_loader, test_loader)

    def _initialize_current_head(self):
        task, first = self._cur_task, self._known_classes
        count = self._total_classes - first
        expected_first = sum(self.data_manager.get_task_size(t) for t in range(task))
        if (
            task <= 0
            or self._prototype_initialized_task == task
            or not self.auxiliary_calibrated
            or first != expected_first
            or count != self.data_manager.get_task_size(task)
        ):
            raise ValueError("Initialize each incremental head once, after matched T0")
        head = self._network.fc.heads[-1][0]
        if (
            not isinstance(head, nn.Linear)
            or head.bias is not None
            or head.weight.shape != (count, self.feature_dim)
        ):
            raise TypeError("New head differs from original RSIAT cosine head")
        dataset = self.data_manager.get_dataset(
            np.arange(first, self._total_classes), source="train", mode="test"
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self._device.type == "cuda",
        )
        with preserve_rng_and_modes(self._network):
            self._network.eval()

            def batches():
                with torch.no_grad():
                    for _, images, labels in loader:
                        with self._network.context(task):
                            features = self._network.extract_vector(images.to(self._device))
                        yield features.detach().float().cpu().numpy(), labels.numpy()
                        self._network.clear_runtime()

            directions, counts = cosine_prototype_directions(
                batches(), first, count, self.feature_dim
            )
            with torch.no_grad():
                norms = head.weight.norm(p=2, dim=1, keepdim=True)
                if not torch.isfinite(norms).all() or bool((norms <= 0).any()):
                    raise ValueError("Invalid original head norms")
                head.weight.copy_(
                    torch.as_tensor(directions, device=head.weight.device, dtype=head.weight.dtype)
                    * norms
                )
        self._prototype_initialized_task = task
        logger.info(
            "Task %d: initialized %d head rows from %d current TRAIN images",
            task,
            count,
            int(counts.sum()),
        )

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, warmup_epoch):
        if self._cur_task <= 0:
            raise ValueError("Import the matching task-zero checkpoint before calibration")
        average = TailParameterAverage(
            optimizer, self.tuned_epochs, self.args["tail_average_epochs"]
        )
        result = super()._init_train(
            train_loader,
            test_loader,
            optimizer,
            AveragingScheduler(scheduler, average),
            warmup_epoch,
        )
        average.apply()
        self._network.clear_runtime()
        self.assert_backbone()
        logger.info(
            "Task %d: averaged final %d/%d incremental epochs (%d tensors)",
            self._cur_task,
            average.samples,
            self.tuned_epochs,
            len(average.parameters),
        )
        return result

    def _stage2_compact_classifier(self, task_size, ca_epochs=5):
        if self.logit_norm is not None or any(
            self.data_manager.get_task_size(t) != task_size for t in range(self._cur_task + 1)
        ):
            raise ValueError("Uniform task sizes required")
        before = tensor_state_hash(self._network.convnet.state_dict())
        self._network.fc.requires_grad_(True)
        optimizer = optim.SGD(
            self._network.fc.parameters(),
            lr=self.init_lr,
            momentum=0.9,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ca_epochs)
        self._network.to(self._device).eval()
        classes, samples = self._total_classes, 256
        for epoch in range(ca_epochs):
            data, labels = [], []
            for class_id in range(classes):
                decay = (class_id // task_size + 1) / (self._cur_task + 1) * 0.1
                mean = torch.tensor(self._class_means[class_id], dtype=torch.float64).to(
                    self._device
                ) * (0.9 + decay)
                covariance = self._class_covs[class_id].to(self._device)
                data.append(MultivariateNormal(mean.float(), covariance.float()).sample((samples,)))
                labels.extend([class_id] * samples)
            inputs = torch.cat(data).float().to(self._device)
            targets = torch.tensor(labels).long().to(self._device)
            permutation = torch.randperm(len(inputs))
            inputs, targets = inputs[permutation], targets[permutation]
            totals = np.zeros(3)
            for index in range(classes):
                start, stop = index * samples, (index + 1) * samples
                logits = self.args["scale"] * self._network.ca_forward(inputs[start:stop])["logits"]
                loss, ce, task_ce = task_ca_loss(
                    logits[:, :classes], targets[start:stop], task_size
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                totals += [loss.item(), ce.item(), task_ce.item()]
            scheduler.step()
            if tensor_state_hash(self._network.convnet.state_dict()) != before:
                raise ValueError("Classifier alignment changed encoder")
            score = self._compute_accuracy(self._network, self.test_loader)
            logger.info(
                "TaskCA Task %d Epoch %d/%d: loss %.4f, classCE %.4f, taskCE %.4f, TEST %.2f",
                self._cur_task,
                epoch + 1,
                ca_epochs,
                *(totals / classes),
                score,
            )
        self._network.zero_grad(set_to_none=True)
