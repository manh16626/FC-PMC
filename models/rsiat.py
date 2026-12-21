import logging

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.base import BaseLearner
from utils.inc_net import SimpleVitNet
from utils.loss import CosineMarginLoss
from utils.toolkit import AutoencoderSigmoid, log_count_parameter, tensor2numpy

logger = logging.getLogger(__name__)


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        if "adapter" not in args["convnet_type"]:
            raise ValueError("RSIAT requires a transformer with adapters")
        self._network = SimpleVitNet(args, True)
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]

        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args

        self.logit_norm = None
        self.tuned_epochs = None
        self.rs_loss_func = RS_Loss(self.args["alpha"], self.args["rs_margin"])
        self.old_ae = None

    def after_task(self):
        self._known_classes = self._total_classes
        self._old_network = self._network.copy().freeze()
        if hasattr(self._old_network, "module"):
            self.old_network_module_ptr = self._old_network.module
        else:
            self.old_network_module_ptr = self._old_network

    def extract_features(self, trainloader, model, args):
        model = model.eval()
        embedding_list = []
        label_list = []
        with torch.no_grad():
            for i, batch in enumerate(trainloader):
                (_, data, label) = batch
                data = data.to(self._device)
                label = label.to(self._device)
                embedding = model.extract_vector(data)
                embedding_list.append(embedding.cpu())
                label_list.append(label.cpu())

        embedding_list = torch.cat(embedding_list, dim=0)
        label_list = torch.cat(label_list, dim=0)
        return embedding_list, label_list

    def incremental_train(self, data_manager):
        self._cur_task += 1

        if self._cur_task == 1 and self.old_ae is None:
            self.old_ae = self._make_incremental_projector()
            self.old_ae.to(self._device)

        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)

        self._network.update_fc(data_manager.get_task_size(self._cur_task))
        self._network_module_ptr = self._network
        logger.info(f"Learning on {self._known_classes}-{self._total_classes}")

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source="train", mode="train"
        )

        self.train_dataset = train_dataset
        logger.info("Training images: %d", len(self.train_dataset))

        self.data_manager = data_manager
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.args.get("workers", 8),
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.args.get("workers", 8),
        )

        if len(self._multiple_gpus) > 1:
            logger.info("Using multiple GPUs")
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        if self._cur_task > 0:
            self._network.to(self._device)
            alignment_loader = self._get_alignment_loader(self.train_loader, data_manager)
            train_embeddings_old, _ = self.extract_features(alignment_loader, self._network, None)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

        if self._cur_task > 0:
            train_embeddings_new, _ = self.extract_features(alignment_loader, self._network, None)
            self._after_incremental_features(train_embeddings_old, train_embeddings_new)

        self._network.fc.backup()
        self._compute_class_mean(data_manager, check_diff=False, oracle=False)
        task_size = data_manager.get_task_size(self._cur_task)

        if self._cur_task > 0 and self.args["ca_epochs"] > 0 and self.args["ca"] is True:
            self._stage2_compact_classifier(task_size, self.args["ca_epochs"])
            if len(self._multiple_gpus) > 1:
                self._network = self._network.module

    def _make_incremental_projector(self):
        return AutoencoderSigmoid(input_dims=768, code_dims=self.args["ae_code_dims"])

    def _get_alignment_loader(self, train_loader, data_manager):
        """Return the loader used for before/after representation alignment."""
        return train_loader

    def _after_incremental_features(self, train_embeddings_old, train_embeddings_new):
        """Preserve the official displacement correction for the baseline."""
        old_class_mean = self._class_means[: self._known_classes]
        gap = self.displacement(train_embeddings_old, train_embeddings_new, old_class_mean, 4.0)
        if self.args["ssca"] is True:
            old_class_mean += gap
            self._class_means[: self._known_classes] = old_class_mean

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._cur_task == 0:
            self.tuned_epochs = self.args["init_epochs"]
            param_groups = [
                {
                    "params": self._network.convnet.blocks[-1].parameters(),
                    "lr": 0.01,
                    "weight_decay": self.args["weight_decay"],
                },
                {
                    "params": self._network.convnet.blocks[:-1].parameters(),
                    "lr": 0.01,
                    "weight_decay": self.args["weight_decay"],
                },
                {
                    "params": self._network.fc.parameters(),
                    "lr": 0.01,
                    "weight_decay": self.args["weight_decay"],
                },
            ]

            if self.args["optimizer"] == "sgd":
                optimizer = optim.SGD(
                    param_groups, momentum=0.9, lr=self.init_lr, weight_decay=self.weight_decay
                )
            elif self.args["optimizer"] == "adam":
                optimizer = optim.AdamW(
                    self._network.parameters(), lr=self.init_lr, weight_decay=self.weight_decay
                )

            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.tuned_epochs, eta_min=self.min_lr
            )
            log_count_parameter(param_groups)
            self._init_train(
                train_loader, test_loader, optimizer, scheduler, self.args["warmup_epoch"]
            )
        else:
            self.tuned_epochs = self.args["inc_epochs"]
            param_groups = []
            param_groups.append(
                {
                    "params": self._network.convnet.parameters(),
                    "lr": self.init_lr,
                    "weight_decay": self.weight_decay,
                }
            )
            param_groups.append(
                {
                    "params": self._network.fc.parameters(),
                    "lr": self.init_lr,
                    "weight_decay": self.weight_decay,
                }
            )
            param_groups.append(
                {
                    "params": self.old_ae.parameters(),
                    "lr": self.args["ae_init_lr"],
                    "weight_decay": self.args["ae_weight_decay"],
                }
            )

            if self.args["optimizer"] == "sgd":
                optimizer = optim.SGD(param_groups, momentum=0.9)
            elif self.args["optimizer"] == "adam":
                optimizer = optim.AdamW(
                    self._network.parameters(), lr=self.init_lr, weight_decay=self.weight_decay
                )

            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.tuned_epochs, eta_min=self.min_lr
            )
            log_count_parameter(param_groups)
            self._init_train(
                train_loader, test_loader, optimizer, scheduler, self.args["warmup_epoch"]
            )

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, warmup_epoch):
        prog_bar = tqdm(range(self.tuned_epochs), disable=None)

        for epoch in prog_bar:
            self._network.train()
            losses = 0.0
            losses_c, losses_rt = 0.0, 0.0
            correct, total = 0, 0

            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits, loss_c, loss_rt = self._compute_rt_loss(
                    inputs, targets, epoch, warmup_epoch
                )
                loss = loss_c + loss_rt
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                losses_c += loss_c.item()
                losses_rt += loss_rt.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)
            scheduler.step()

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            test_acc = self._compute_accuracy(self._network, test_loader)
            info = (
                f"Task {self._cur_task}, epoch {epoch + 1}/{self.tuned_epochs} "
                f"loss {losses / len(train_loader):.3f}, classification {losses_c / len(train_loader):.3f}, "
                f"steering {losses_rt / len(train_loader):.3f}, train {train_acc:.2f}, test {test_acc:.2f}"
            )
            prog_bar.set_description(info)
        logger.info(info)

    def _inc_loss(self, features, features_old):
        features_old = self.old_ae(features_old)
        loss_align = nn.MSELoss()(features, features_old)
        features_old_norm = F.normalize(features_old, p=2, dim=1)
        protos = torch.from_numpy(self._class_means).float().to(self._device, non_blocking=True)
        protos = self.old_ae(protos)
        protos = F.normalize(protos, p=2, dim=1)
        similarity = torch.matmul(protos, features_old_norm.t())
        loss_orth = similarity.sum() / (similarity.shape[0] * similarity.shape[1])
        return self.args["beta"] * loss_align + self.args["gamma"] * loss_orth

    def _compute_rt_loss(self, inputs, targets, epoch=None, warmup_epoch=10):
        loss_cos = CosineMarginLoss(s=self.args["scale"], m=self.args["margin"])
        features = self._network_module_ptr.extract_vector(inputs)
        logits = self._network_module_ptr.fc(features)["logits"]
        loss_c = loss_cos(logits[:, self._known_classes :], targets - self._known_classes)

        if self._cur_task == 0:
            lambda_rs = self.args["lambda_rs"] * min(1.0, epoch / warmup_epoch)
            loss_base = lambda_rs * self.rs_loss_func(features, targets)
            return logits, loss_c, loss_base

        features_old = self.old_network_module_ptr.extract_vector(inputs)
        loss_inc = self._inc_loss(features, features_old)
        return logits, loss_c, loss_inc


class RS_Loss(nn.Module):
    def __init__(self, lamda=0.5, margin=0.5):
        super().__init__()
        self.lamda = lamda
        self.margin = margin

    def forward(self, features, labels):
        device = features.device
        features = F.normalize(features, p=2, dim=1)
        labels = labels[:, None]
        mask = torch.eq(labels, labels.t()).float().to(device)
        eye = torch.eye(mask.size(0), device=device)
        mask_pos = mask - eye
        mask_neg = 1.0 - mask
        dot_prod = torch.matmul(features, features.t())

        pos_loss = F.relu(1.0 - dot_prod) * mask_pos
        neg_loss = F.relu(dot_prod - self.margin) * mask_neg
        loss = pos_loss.sum() / (mask_pos.sum() + 1e-6) + self.lamda * neg_loss.sum() / (
            mask_neg.sum() + 1e-6
        )

        return loss
