"""Supervised contrastive loss on the current TRAIN minibatch only."""

import math

import torch
from torch.nn import functional as F


def supervised_contrastive_loss(features, labels, temperature=0.1):
    if (
        features.ndim != 2
        or labels.ndim != 1
        or len(features) != len(labels)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Expected matched feature vectors and labels")
    if not torch.isfinite(features).all():
        raise FloatingPointError("Nonfinite contrastive features")
    if len(labels) < 2:
        return features.sum() * 0
    embeddings = F.normalize(features.float(), dim=1)
    scores = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    valid = positives.any(dim=1)
    if not bool(valid.any()):
        return features.sum() * 0
    scores = scores.masked_fill(diagonal, -torch.inf)
    log_prob = scores - torch.logsumexp(scores, dim=1, keepdim=True)
    positive_log_prob = log_prob.masked_fill(~positives, 0).sum(dim=1)
    return -(positive_log_prob[valid] / positives.sum(dim=1)[valid]).mean()
