"""
FedLaMA: Federated Layer-wise Mean Alignment
--------------------------------------------
Client side. Local training adds a differentiable regularizer that pulls
each layer's parameter mean toward the server-broadcast target mean.

Drops into PFLlib as system/flcore/clients/clientLaMA.py.
"""

import time
import numpy as np
import torch

from flcore.clients.clientbase import Client


class clientLaMA(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        # Regularization strength for the layer-mean alignment term.
        # Exposed as CLI arg (see main.py). Sensible sweep: 1e-3 .. 1.0.
        self.lamda = getattr(args, 'lamda', 0.1)

        # If True, exclude BatchNorm affine params from the regularizer
        # (à la FedBN — BN params are often best kept local).
        self.exclude_bn = getattr(args, 'exclude_bn', True)

        # Target means received from the server: {param_name: 0-dim tensor}
        self.target_layer_means = None

    # ------------------------------------------------------------------ #
    # Utility: which params participate in mean alignment
    # ------------------------------------------------------------------ #
    def _is_regularized_param(self, name: str) -> bool:
        if not self.exclude_bn:
            return True
        # Heuristic: skip anything that looks like BatchNorm affine params.
        lowered = name.lower()
        return 'bn' not in lowered and 'batchnorm' not in lowered

    # ------------------------------------------------------------------ #
    # Server interface
    # ------------------------------------------------------------------ #
    def set_layer_means(self, target_layer_means):
        """Store the aggregated per-layer means broadcast by the server.
        Detached and moved to the client's device."""
        self.target_layer_means = {
            name: m.clone().detach().to(self.device)
            for name, m in target_layer_means.items()
        }

    def get_layer_means(self):
        """Compute current per-layer means of the local model.
        Returns {param_name: 0-dim CPU tensor}. Detached — pure data upload."""
        means = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if not self._is_regularized_param(name):
                continue
            means[name] = param.data.mean().detach().cpu().clone()
        return means

    # ------------------------------------------------------------------ #
    # Regularizer
    # ------------------------------------------------------------------ #
    def _mean_alignment_loss(self) -> torch.Tensor:
        """L_reg = sum_l ( mean(w^(l)) - mu_target^(l) )^2

        Differentiable: gradient w.r.t. each element of w^(l) is a constant
        (across the layer) proportional to (mean(w^(l)) - mu_target^(l))."""
        if self.target_layer_means is None:
            return torch.zeros((), device=self.device)

        loss = torch.zeros((), device=self.device)
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.target_layer_means:
                continue
            current_mean = param.mean()  # differentiable
            target = self.target_layer_means[name]  # detached constant
            loss = loss + (current_mean - target) ** 2
        return loss

    # ------------------------------------------------------------------ #
    # Local training
    # ------------------------------------------------------------------ #
    def train(self):
        trainloader = self.load_train_data()

        self.model.train()
        start_time = time.time()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max(2, max_local_epochs // 2))

        for _ in range(max_local_epochs):
            for x, y in trainloader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                output = self.model(x)
                task_loss = self.loss(output, y)
                reg_loss = self._mean_alignment_loss()
                loss = task_loss + 0.5 * self.lamda * reg_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time