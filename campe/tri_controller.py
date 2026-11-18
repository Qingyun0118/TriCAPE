"""Evidence hooks for the independent three-domain protocol."""
from __future__ import annotations

import math

import numpy as np

from .policy import AdaptiveController
from .tri_config import TriDomainConfig


class EvidenceAwareController(AdaptiveController):
    """Keep the frozen CAMPE policy and configure only its three evidence hooks."""

    def __init__(self, *args, tri_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tri_config = tri_config or TriDomainConfig(sim=self.cfg)

    def set_evidence(self, ev, flags, obs=None):
        self.evidence_rate_multiplier = 1.0
        self.evidence_weight_multiplier = 1.0
        self.evidence_residual_prior = None
        if ev is None:
            return
        rel = float(ev["reliability"])
        recent = math.exp(-float(ev["change_age"]) / 10.0) * float(ev["change_flag"])
        communication = 0.0 if obs is None else float(np.clip(
            0.65 * np.mean(obs["per"]) + 0.10 * np.mean(obs["aoi"]), 0.0, 1.0))
        if flags.evidence_gate:
            cfg = self.tri_config
            gate = float(np.clip(1.0 + cfg.gate_up_gain * rel * recent
                                 - cfg.gate_down_gain * communication * (1.0 - rel * recent),
                                 cfg.gate_min, cfg.gate_max))
            self.evidence_rate_multiplier = gate
            self.evidence_weight_multiplier = gate
        if flags.evidence_prior:
            self.evidence_residual_prior = (np.asarray(ev["c_deep"], dtype=np.float64).copy(),
                                            self.tri_config.prior_beta * rel)
