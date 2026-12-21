"""Fixed last-five-epoch parameter averaging without changing optimizer steps."""

import torch


class TailParameterAverage:
    def __init__(self, optimizer, total_epochs, tail_epochs):
        if not 0 < tail_epochs <= total_epochs:
            raise ValueError("Invalid averaging window")
        seen = set()
        self.parameters = []
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter))
                    self.parameters.append(parameter)
        if not self.parameters:
            raise ValueError("No trainable parameters to average")
        self.total_epochs = total_epochs
        self.tail_epochs = tail_epochs
        self.epochs_seen = 0
        self.samples = 0
        self.means = None

    def after_epoch(self):
        self.epochs_seen += 1
        if self.epochs_seen > self.total_epochs:
            raise ValueError("More epochs than declared")
        if self.epochs_seen <= self.total_epochs - self.tail_epochs:
            return
        with torch.no_grad():
            if self.means is None:
                self.means = [parameter.detach().clone() for parameter in self.parameters]
            else:
                for mean, parameter in zip(self.means, self.parameters):
                    mean.lerp_(parameter.detach(), 1.0 / (self.samples + 1))
            self.samples += 1

    def apply(self):
        if self.epochs_seen != self.total_epochs or self.samples != self.tail_epochs:
            raise ValueError("Incomplete averaging window")
        with torch.no_grad():
            for mean, parameter in zip(self.means, self.parameters):
                if not torch.isfinite(mean).all():
                    raise ValueError("Nonfinite averaged parameter")
                parameter.copy_(mean)


class AveragingScheduler:
    """Delegate exactly one scheduler step and snapshot after each epoch."""

    def __init__(self, scheduler, average):
        self.scheduler = scheduler
        self.average = average

    def step(self, *args, **kwargs):
        result = self.scheduler.step(*args, **kwargs)
        self.average.after_epoch()
        return result

    def __getattr__(self, name):
        return getattr(self.scheduler, name)
