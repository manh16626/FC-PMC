"""Cosine margin objective for the class and auxiliary heads."""

import torch
from torch import nn


class CosineMarginLoss(nn.Module):
    def __init__(self, s, m):
        super().__init__()
        self.s = s
        self.m = m

    def forward(self, logits, labels):
        positive = self.s * (torch.diagonal(logits.transpose(0, 1)[labels]) - self.m)
        negatives = torch.stack(
            [torch.cat((logits[i, :y], logits[i, y + 1 :])) for i, y in enumerate(labels)]
        )
        normalizer = torch.exp(positive) + torch.sum(torch.exp(self.s * negatives), dim=1)
        return -(positive - torch.log(normalizer)).mean()
