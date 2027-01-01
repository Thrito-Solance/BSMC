"""Fail-closed partitioning and pooling of provenance manifests."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Mapping

from .provenance import canonical_digest

REQUIRED_MANIFEST_FIELDS = (
    "config_sha256",
    "seed_sequence_root",
    "seed_namespace",
    "mse_kind",
    "n_clipped",
    "invalid_fraction",
    "stochastic_warning",
    "approx_flags",
    "goodhart_caveats",
    "cryptographic_signature",
    "content_sha256",
)


@dataclass(frozen=True)
class AggregationPolicy:
    require_full_mse: bool = True
    max_invalid_fraction: float = 0.0
    allow_clipped: bool = False
    allow_approx_crn: bool = False
    require_zero_jitter_mh: bool = True
    allow_stochastic_warning: bool = False
    allow_uncertified_override: bool = False
    override_disclosure: str = ""


@dataclass(frozen=True)
class AggregationResult:
    certified: tuple[dict, ...]
    quarantined: tuple[dict, ...]
    pooling_disclosure: tuple[str, ...]
    pooled_override: tuple[dict, ...]


def _validate_manifest(manifest: object) -> list[str]:
    if not isinstance(manifest, Mapping):
        return ["manifest is not a mapping"]
    reasons = []
    for field in REQUIRED_MANIFEST_FIELDS:
        if field not in manifest:
            reasons.append(f"missing required field: {field}")
    if "config_sha256" in manifest and not _is_sha256(manifest["config_sha256"]):
        reasons.append("malformed config_sha256")
    if "content_sha256" in manifest and not _is_sha256(manifest["content_sha256"]):
        reasons.append("malformed content_sha256")
    if "schema_version" in manifest and (
        isinstance(manifest["schema_version"], bool)
        or not isinstance(manifest["schema_version"], int)
        or manifest["schema_version"] != 1
    ):
        reasons.append("unsupported or malformed schema_version")
    has_spec = "mathematical_spec" in manifest
    has_spec_digest = "mathematical_spec_sha256" in manifest
    if has_spec != has_spec_digest:
        reasons.append("mathematical_spec and mathematical_spec_sha256 must appear together")
    elif has_spec:
        spec = manifest["mathematical_spec"]
        spec_digest = manifest["mathematical_spec_sha256"]
        if not isinstance(spec, Mapping):
            reasons.append("malformed mathematical_spec")
        elif not _is_sha256(spec_digest):
            reasons.append("malformed mathematical_spec_sha256")
        else:
            try:
                if canonical_digest(spec) != spec_digest:
                    reasons.append("mathematical_spec_sha256 mismatch")
            except (TypeError, ValueError):
                reasons.append("mathematical_spec cannot be canonically serialized")
    if "seed_sequence_root" in manifest and (
        isinstance(manifest["seed_sequence_root"], bool)
        or not isinstance(manifest["seed_sequence_root"], int)
        or manifest["seed_sequence_root"] < 0
    ):
        reasons.append("malformed seed_sequence_root")
    if "seed_namespace" in manifest and not isinstance(manifest["seed_namespace"], str):
        reasons.append("malformed seed_namespace")
    if "n_clipped" in manifest and (
        isinstance(manifest["n_clipped"], bool)
        or not isinstance(manifest["n_clipped"], int)
        or manifest["n_clipped"] < 0
    ):
        reasons.append("malformed n_clipped")
    if "invalid_fraction" in manifest:
        value = manifest["invalid_fraction"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
            reasons.append("malformed invalid_fraction")
    if "stochastic_warning" in manifest and not isinstance(manifest["stochastic_warning"], bool):
        reasons.append("malformed stochastic_warning")
    if "approx_flags" in manifest and not isinstance(manifest["approx_flags"], Mapping):
        reasons.append("malformed approx_flags")
    if "goodhart_caveats" in manifest and not isinstance(manifest["goodhart_caveats"], list):
        reasons.append("malformed goodhart_caveats")
    if "content_sha256" in manifest and _is_sha256(manifest["content_sha256"]):
        payload = {key: value for key, value in manifest.items() if key != "content_sha256"}
        try:
            if canonical_digest(payload) != manifest["content_sha256"]:
                reasons.append("content_sha256 mismatch")
        except (TypeError, ValueError):
            reasons.append("manifest cannot be canonically serialized")
    return reasons


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def aggregate_manifests(
    manifests: Iterable[object],
    policy: AggregationPolicy | None = None,
) -> AggregationResult:
    policy = policy or AggregationPolicy()
    if not 0 <= policy.max_invalid_fraction <= 1:
        raise ValueError("max_invalid_fraction must be in [0, 1]")

    certified = []
    quarantined = []
    disclosures = []
    for manifest in manifests:
        reasons = _validate_manifest(manifest)
        if not isinstance(manifest, Mapping):
            quarantined.append({"_quarantine_reasons": reasons})
            continue

        if policy.require_full_mse and "mse_kind" in manifest:
            if manifest.get("mse_kind") == "variance_only":
                reasons.append("variance_only MSE is uncertified")

        if not policy.allow_clipped and manifest.get("n_clipped", 0) > 0:
            reasons.append("n_clipped > 0")
        invalid_fraction = manifest.get("invalid_fraction")
        if isinstance(invalid_fraction, (int, float)) and not isinstance(invalid_fraction, bool):
            if float(invalid_fraction) > policy.max_invalid_fraction:
                reasons.append("invalid_fraction exceeds policy")

        approx_flags = manifest.get("approx_flags")
        if isinstance(approx_flags, Mapping):
            if not policy.allow_approx_crn and approx_flags.get("approx_crn_comparison") is True:
                reasons.append("approximate CRN comparison not allowed")
            # Deliberately stricter than Lean's exactMH-only condition: this
            # aggregation policy requires explicit zero-jitter certification
            # for every sampler class.
            if policy.require_zero_jitter_mh and approx_flags.get("exact_mh_or_jitter_zero") is not True:
                reasons.append("zero-jitter exact MH not certified")

        if not policy.allow_stochastic_warning and manifest.get("stochastic_warning") is True:
            reasons.append("stochastic_warning is true")

        if reasons:
            quarantined_entry = dict(manifest)
            quarantined_entry["_quarantine_reasons"] = reasons
            quarantined.append(quarantined_entry)
        else:
            certified.append(dict(manifest))

    if quarantined:
        override_allowed = (
            policy.allow_uncertified_override
            and isinstance(policy.override_disclosure, str)
            and bool(policy.override_disclosure.strip())
        )
        if override_allowed:
            disclosures.append(policy.override_disclosure.strip())
            pooled_override = tuple(dict(entry) for entry in quarantined)
        else:
            for entry in quarantined:
                disclosures.append(
                    "UNCERTIFIED RUN BLOCKED: " + "; ".join(entry["_quarantine_reasons"])
                )
            pooled_override = ()
    else:
        pooled_override = ()

    return AggregationResult(
        certified=tuple(certified),
        quarantined=tuple(quarantined),
        pooling_disclosure=tuple(disclosures),
        pooled_override=pooled_override,
    )
