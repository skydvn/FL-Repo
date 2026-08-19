"""
Optional experiment logger for PFLlib.
Currently wraps Weights & Biases; easy to extend to other backends.

Drops into PFLlib as system/flcore/utils/logger.py.

Enable via CLI flags:
    --use_wandb --wandb_project MyProject [--wandb_entity <team>] [--wandb_run_name <name>]

Design:
- `wandb` is an optional dependency; missing → silent no-op with a printed warning.
- One wandb run per trial (PFLlib's `--times` argument). Runs of the same
  (algorithm, dataset) are grouped so the wandb UI can aggregate across seeds.
- Algorithm-specific metrics can be added by calling `self.logger.log({...})`
  from within a subclass's train loop.
"""

from typing import Any, Dict, Optional


class ExperimentLogger:
    """Thin wrapper around wandb. No-op when disabled or wandb is missing."""

    def __init__(self, args, times: int = 0):
        self.enabled = getattr(args, 'use_wandb', False)
        self.args = args
        self.times = times
        self._wandb = None

        if self.enabled:
            self._init_wandb()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _init_wandb(self):
        try:
            import wandb
        except ImportError:
            print("[Logger] --use_wandb set but `wandb` is not installed. "
                  "Run `pip install wandb`. Continuing without logging.")
            self.enabled = False
            return

        self._wandb = wandb

        run_name = getattr(self.args, 'wandb_run_name', None)
        if not run_name:
            run_name = (
                f"{self.args.algorithm}_{self.args.dataset}"
                f"_{self.args.model}_t{self.times}"
            )

        # Group trials of the same (algorithm, dataset) together
        group = f"{self.args.algorithm}_{self.args.dataset}"

        self._wandb.init(
            project=getattr(self.args, 'wandb_project', 'FL-Repo'),
            entity=getattr(self.args, 'wandb_entity', None),
            name=run_name,
            group=group,
            job_type=f"trial_{self.times}",
            config=vars(self.args),
            reinit=True,  # allow multiple runs per process (--times > 1)
        )

    # ------------------------------------------------------------------ #
    # Logging interface
    # ------------------------------------------------------------------ #
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log a dict of scalar metrics for one step."""
        if not self.enabled or self._wandb is None:
            return
        if step is not None:
            self._wandb.log(metrics, step=step)
        else:
            self._wandb.log(metrics)

    def log_summary(self, key: str, value: Any):
        """Log a one-off final metric (goes to run summary, not time series)."""
        if not self.enabled or self._wandb is None:
            return
        self._wandb.summary[key] = value

    def finish(self):
        """Close the current wandb run. Safe to call multiple times."""
        if self.enabled and self._wandb is not None:
            self._wandb.finish()
            self._wandb = None