"""Bounded routing signals for epistemic guards."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping


class ThermostatState(str, Enum):
    NORMAL = "NORMAL"
    ESCALATED = "ESCALATED"
    ABSTAIN_OR_QUARANTINE = "ABSTAIN_OR_QUARANTINE"


@dataclass(frozen=True)
class ThermostatSignal:
    route: str
    metadata: tuple[tuple[str, object], ...] = ()

    def metadata_dict(self) -> dict[str, object]:
        return dict(self.metadata)


@dataclass
class EpistemicThermostat:
    escalation_cap: int = 3
    cooldown: int = 2
    ess_deadband: float = 100.0
    pit_drift_deadband: float = 0.1
    state: ThermostatState = ThermostatState.NORMAL
    escalation_count: int = 0
    cooldown_remaining: int = 0

    def __post_init__(self) -> None:
        if self.escalation_cap < 1:
            raise ValueError("escalation_cap must be positive")
        if self.cooldown < 0:
            raise ValueError("cooldown must be non-negative")
        if self.ess_deadband < 0:
            raise ValueError("ess_deadband must be non-negative")
        if self.pit_drift_deadband < 0:
            raise ValueError("pit_drift_deadband must be non-negative")

    def observe(self, verified: Mapping[str, object]) -> tuple[ThermostatState, list[ThermostatSignal]]:
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return self.state, []

        routes: list[ThermostatSignal] = []
        if verified.get("mse_kind") == "variance_only":
            routes.append(ThermostatSignal("contour_check", (("reason", "mlmc_bias_uncertified"),)))

        if verified.get("tail_stress_flag") is True:
            metadata = (
                ("coordination", verified.get("coordination")),
                ("regime", verified.get("regime")),
            )
            routes.append(ThermostatSignal("tail_review", metadata))

        ess = verified.get("ess")
        lag_autocorrelation = verified.get("lag_autocorrelation")
        if isinstance(ess, (int, float)) and ess < self.ess_deadband:
            routes.append(ThermostatSignal(
                "geometry_reparameterization",
                (("reason", "low_ess"), ("lag_autocorrelation", lag_autocorrelation)),
            ))
        elif isinstance(lag_autocorrelation, (int, float)) and lag_autocorrelation > 0.9:
            routes.append(ThermostatSignal(
                "geometry_reparameterization",
                (("reason", "high_lag_autocorrelation"), ("lag_autocorrelation", lag_autocorrelation)),
            ))

        saddle_ties = verified.get("saddle_ties")
        if saddle_ties in (5, 10, (5, 10)):
            routes.append(ThermostatSignal(
                "separatrix_refinement",
                (("cases", str(saddle_ties)),),
            ))

        glut_escalated = verified.get("glut_escalated") is True
        pit_variance_ratio = verified.get("pit_variance_ratio")
        pit_drift = isinstance(pit_variance_ratio, (int, float)) and abs(float(pit_variance_ratio) - 1.0) > self.pit_drift_deadband
        if glut_escalated or pit_drift:
            routes.append(ThermostatSignal(
                "model_quarantine",
                (
                    ("glut_escalated", glut_escalated),
                    ("pit_variance_ratio", pit_variance_ratio),
                ),
            ))

        if routes:
            self.escalation_count = min(self.escalation_count + 1, self.escalation_cap)
            self.cooldown_remaining = self.cooldown
            self.state = (
                ThermostatState.ABSTAIN_OR_QUARANTINE
                if self.escalation_count >= self.escalation_cap
                else ThermostatState.ESCALATED
            )
        return self.state, routes


def route_verified_signals(
    thermostat: EpistemicThermostat,
    verified: Mapping[str, object],
) -> tuple[ThermostatState, list[ThermostatSignal]]:
    """Gating hook: routing occurs only for caller-verified signal keys."""
    return thermostat.observe(verified)
