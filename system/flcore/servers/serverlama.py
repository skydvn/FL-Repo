"""
FedLaMA: Federated Layer-wise Mean Alignment
--------------------------------------------
Server side. Clients only send/receive scalar per-layer means after a
one-time full-model warm start. Aggregation is a sample-weighted mean of
those scalars, computed per parameter tensor.

Drops into PFLlib as system/flcore/servers/serverLaMA.py.
"""

import time
import copy
import torch

from flcore.clients.clientLaMA import clientLaMA
from flcore.servers.serverbase import Server


class FedLaMA(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # Standard PFLlib client setup
        self.set_slow_clients()
        self.set_clients(clientLaMA)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []

        # Aggregated per-layer means: dict {param_name: 0-dim tensor}
        self.global_layer_means = None

        # One-time warm start: broadcast full initial weights.
        # After this, only scalar means are exchanged.
        self._broadcast_initial_model()

    # ------------------------------------------------------------------ #
    # Warm start
    # ------------------------------------------------------------------ #
    def _broadcast_initial_model(self):
        """Round-0 full-model broadcast. Ensures all clients start from an
        identical, sensible initialization. Without this, mean-alignment
        alone is too weak to coordinate learning."""
        for client in self.clients:
            client.set_parameters(self.global_model)

    # ------------------------------------------------------------------ #
    # Main training loop
    # ------------------------------------------------------------------ #
    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()

            # From round 1 onward, ship scalar means (not full weights)
            if self.global_layer_means is not None:
                self.send_layer_means()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.receive_layer_means()
            self.aggregate_layer_means()

            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])

            if self.auto_break and self.check_done(
                    acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()

    # ------------------------------------------------------------------ #
    # Communication: means only
    # ------------------------------------------------------------------ #
    def send_layer_means(self):
        assert len(self.clients) > 0
        for client in self.clients:
            start_time = time.time()
            client.set_layer_means(self.global_layer_means)
            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_layer_means(self):
        assert len(self.selected_clients) > 0

        # Simplification: no drop-out modeling for the means channel.
        # (The payload is O(L) scalars; drop-out has negligible effect here.)
        active_clients = self.selected_clients

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_layer_means = []
        tot_samples = 0
        for client in active_clients:
            tot_samples += client.train_samples
            self.uploaded_ids.append(client.id)
            self.uploaded_weights.append(client.train_samples)
            self.uploaded_layer_means.append(client.get_layer_means())
        for j, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[j] = w / tot_samples

    def aggregate_layer_means(self):
        """Sample-weighted average of per-layer means, per parameter tensor."""
        assert len(self.uploaded_layer_means) > 0

        # Initialize with zeros using the first client's structure
        self.global_layer_means = {
            name: torch.zeros_like(m)
            for name, m in self.uploaded_layer_means[0].items()
        }
        for w, means in zip(self.uploaded_weights, self.uploaded_layer_means):
            for name, m in means.items():
                self.global_layer_means[name] += w * m

        # Log FedLaMA-specific diagnostic: how tight is the mean alignment?
        if self.uploaded_layer_means and self.global_layer_means:
            gaps = []
            for means in self.uploaded_layer_means:
                for name, m in means.items():
                    gaps.append(abs(m.item() - self.global_layer_means[name].item()))
            mean_gap = sum(gaps) / max(len(gaps), 1)
            self.logger.log({"mean_alignment_gap": mean_gap}, step=len(self.rs_test_acc) - 1)
