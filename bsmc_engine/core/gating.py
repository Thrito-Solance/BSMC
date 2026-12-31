"""Static feature gates and aggregate configuration validation."""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Iterable
import importlib

from .thermostat import EpistemicThermostat, ThermostatState, ThermostatSignal


class GateError(ValueError):
    pass


Gate = namedtuple("Gate", ["name", "enabled", "requirements"])


def static_gate(name: str, enabled: bool, requirements: Iterable[str] = ()) -> Gate:
    if not name:
        raise GateError("gate name must be non-empty")
    requirements = tuple(requirements)
    if enabled and any(not isinstance(requirement, str) or not requirement for requirement in requirements):
        raise GateError(f"gate {name!r} has invalid requirements")
    return Gate(name, bool(enabled), requirements)


def dependency_available(requirement: str, importer=importlib.import_module) -> bool:
    try:
        importer(requirement)
        return True
    except (ImportError, ModuleNotFoundError):
        return False


def aggregate_gates(
    gates: Iterable[Gate],
    probe=None,
    importer=importlib.import_module,
) -> None:
    errors = []
    for gate in gates:
        if gate.enabled and gate.requirements:
            checker = probe
            for requirement in gate.requirements:
                if checker is None:
                    available = dependency_available(requirement, importer)
                elif callable(checker):
                    result = checker(requirement)
                    available = bool(result)
                else:
                    available = bool(checker.get(requirement, False))
                if not available:
                    errors.append(f"gate {gate.name!r} requires unavailable dependency {requirement!r}")
    if errors:
        raise GateError("; ".join(errors))
